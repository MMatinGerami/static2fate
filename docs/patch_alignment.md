# Does temporal attention keep looking at the same cell?

**On raw microscope fields, searching for a matching patch helped follow a moving cell. On crops that the tracker had already centered, the measurable benefit was mostly away from the focal nucleus.** Over two hours, hard matching increased the fraction of patch pixels belonging to the original cell by 13.5 percentage points on doxorubicin and 6.9 points on black phosphorus. The improvement in spatial correspondence did not translate into better death-timing probabilities. [Protocol and decision timeline](patch_alignment_protocol.md)

![Opening and two-hour images of the same cell, with fixed and matched patches, beside estimates across all fields](../results/figures/patch_alignment.png)

The yellow contour is the published whole-cell outline. The example is the first doxorubicin nucleus in field and label order for which the fixed center left the annotated cell and hard matching recovered it (DU145_do_1, opening nucleus 5, reference identity 7). The intervals at right come from all qualifying patches in the respective analyses. The top row accumulates four half-hour updates. The other rows measure one half-hour step after tracker recentering. Images cropped from Vičar et al., CC BY 4.0. [Source fluorescence](https://doi.org/10.5281/zenodo.4531900) · [Source masks](https://doi.org/10.5281/zenodo.2601562)

## Following a patch in a raw field

We anchored a 17 × 17 native-pixel patch in each opening nucleus, then followed it through four observed half-hour steps. At each step we compared its preceding real image with 81 nearby patches, using normalized image correlation and a Gaussian preference for shorter moves. Hard matching selected one patch. Soft matching averaged the candidate patches with these weights and used the weighted center for the next step. A distance-only control used the same neighborhood and ignored the image match. The frozen procedure saw only Hoechst images when issuing positions and forecasts. [Implementation](../src/static2fate/patch_alignment.py)

The spatial outcome was the fraction of a patch occupied by the same published cell identity as at opening. The masks cover whole cells. Two patches can lie inside the same cell while depicting different intracellular structures. Of 1,589 doxorubicin and 1,008 black-phosphorus opening nuclei, 671 and 511 respectively had unique source identities, all present in the two-hour mask. The source annotated complete tracks. Thus the spatial results apply to the identifiable subset. Each of the 21 previously verified fields per treatment contributed to the estimate. [Reference linkage and field verification](online_nuclear.md) · [Study, PMID 32005874](https://pubmed.ncbi.nlm.nih.gov/32005874/)

| Two-hour result | Doxorubicin | Black phosphorus |
|---|---:|---:|
| Same-cell pixels, fixed coordinate | 79.2% | 90.1% |
| Same-cell pixels, hard match | **92.7%** | **97.0%** |
| Same-cell pixels, soft match | 89.9% | 93.8% |
| Same-cell pixels, distance-only weights | 69.4% | 77.7% |
| Hard minus fixed, percentage points (95% interval) | +13.5 (+8.4 to +18.8) | +6.9 (+3.0 to +11.6) |
| Soft minus fixed, percentage points (95% interval) | +10.7 (+6.1 to +15.5) | +3.7 (+0.4 to +7.7) |

We averaged cells in each field, fields in each cell line, and the three lines equally. Paired 95% intervals resampled fields within line, 2,000 draws with seed 42 and independent streams by line. Two-sided field sign flips used 19,999 draws. Benjamini–Yekutieli adjusted p-values across the four primary comparisons were 0.00021 for both hard matches, 0.00028 for soft matching on doxorubicin and 0.122 for soft matching on black phosphorus. A short-range prior alone spread weight into surrounding tissue. [Field-level results](../results/tables/patch_alignment_fields.csv) · [Paired effects and multiplicity correction](../results/tables/patch_alignment_effects.csv)

## How much alignment remains after centering?

The project's video generator already crops around a tracked nucleus. We tested the residual alignment question on these Vicar fields using the independent centroid tracker. We sampled up to 24 opening nuclei per field, 499 on doxorubicin and 443 on black phosphorus, before examining source masks. At each adjacent pair of observations we translated a 3 × 3 patch grid by the measured focal-cell displacement. We then asked what an additional local image match gained over that recentered grid. The eight peripheral patches were classified by which source cell occupied at least 60% of the preceding patch. A cell can contribute several patches and times. The independent sampling unit for uncertainty was the field. [Per-field counts and estimates](../results/tables/patch_centered_fields.csv)

| Patch location | Doxorubicin patch pairs | Hard-match gain, points (95% interval) | Black-phosphorus patch pairs | Hard-match gain, points (95% interval) |
|---|---:|---:|---:|---:|
| Center | 943 | +0.08 (−0.30 to +0.50) | 1,086 | +0.16 (−0.20 to +0.73) |
| Peripheral, on the focal cell | 3,364 | +1.71 (+1.39 to +2.07) | 3,005 | +0.92 (+0.45 to +1.53) |
| Peripheral, on another cell | 586 | +2.96 (+1.24 to +4.66) | 355 | +2.49 (+0.75 to +4.34) |

At the center, recentering alone kept 97.1% and 97.8% of pixels on their original cell. The largest residual gain was on neighboring cells, which can move independently of the nucleus used to center the crop. These exploratory intervals followed the raw-field comparison. They describe measured half-hour motion, with no transformer training. The earlier trained 3 × 3 attention adapter also gave little improvement in generated nuclear area. Together, the two experiments favor testing motion alignment for peripheral tokens when predicting neighboring tissue. The current generator has little measured room for a central-patch correction at this cadence. [All centered hard and soft comparisons](../results/tables/patch_centered_summary.csv) · [Earlier generator adapter experiment](observed_forecasts.md#history-and-motion-in-the-generator)

## Did better correspondence improve fate forecasts?

For each opening nucleus, we read nuclear area and native mean Hoechst from the detected nucleus at the method's estimated center. We issued the existing frozen timing update when a nucleus covered the two-hour point. Otherwise we retained the opening score. All policies were scored on the same opening cohort with a documented death at hour four or later, including missed two-hour updates. The target was death by hour 12 among those documented deaths. This yields 452 doxorubicin cases and 405 black-phosphorus cases. These denominators differ from the earlier experiment restricted to nuclei that received a centroid-tracked update. [Frozen timing model and training population](online_nuclear.md)

| Policy | Doxorubicin updates / 452 | AUROC ↑ | Brier error ↓ | Black-phosphorus updates / 405 | AUROC ↑ | Brier error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Keep opening score | 0 | 0.623 | **0.206** | 0 | **0.505** | **0.237** |
| Fixed coordinate | 322 | 0.581 | 0.264 | 349 | 0.359 | 0.526 |
| Existing centroid tracker | 419 | 0.592 | 0.291 | 376 | 0.477 | 0.496 |
| Hard match | 427 | 0.619 | 0.283 | 386 | 0.400 | 0.544 |
| Soft match | 409 | 0.641 | 0.274 | 373 | 0.430 | 0.538 |

Hard matching increased Brier error against opening by 0.077 (95% interval 0.043 to 0.114) on doxorubicin and 0.307 (0.272 to 0.340) on black phosphorus. The doxorubicin soft-match AUROC gain over opening was 0.018 (−0.091 to +0.130). Updates can also converge on a single detected nucleus. Across all opening anchors, 202 of 1,428 hard updates on doxorubicin and 142 of 927 on black phosphorus shared a detection with at least one other update. A one-to-one tracker avoids that collision. These results support patch matching as a way to follow local tissue while keeping the opening model as the reference for timing. [Coverage and collisions](../results/tables/patch_alignment_coverage.csv) · [Paired forecast differences](../results/tables/patch_alignment_fate_effects.csv)

Independent same-endpoint replication of the frozen nuclear model remains open. One published dataset considered here has manually tracked apoptosis and mitosis at half-hour intervals, but its three channels measure cell cycle, circadian activity and p53 activity. Substituting one of those channels for native Hoechst would change the model inputs. [Bürger et al., DOI 10.1371/journal.pcbi.1014813](https://doi.org/10.1371/journal.pcbi.1014813)

A subsequent experiment used the measured motion to steer the trained video generator and compared its predictions with the actual next images. [Generated video and short-horizon neighbor motion](generator_motion.md)

## Reproduction

The cached raw prefixes, verified masks and opening-cohort tables from scripts 76–81 supply the input. All steps run on CPU with one numerical thread. The raw-field replay saves patch positions and weights locally before the audit reads reference identities. The figure is illustrative and its selection does not enter the estimates. [Source preparation](online_nuclear.md#reproduce-the-study)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
uv run --offline --frozen scripts/88_patch_alignment.py do
uv run --offline --frozen scripts/88_patch_alignment.py bp
uv run --offline --frozen scripts/89_patch_alignment_audit.py
uv run --offline --frozen scripts/90_centered_patch_audit.py
uv run --offline --frozen scripts/91_patch_alignment_figure.py
uv run --offline --frozen pytest -q
```

To try all four experimental patch policies on one new field, provide a single-plane, single-channel native Hoechst TIFF at 1.59 pixels/µm acquired every 30 minutes. The command uses the first five pages. The output has one row per opening nucleus and method, the opening and optional updated score, the two-hour detection label and the fallback score. It requires a new output path.

```sh
uv run --offline --frozen scripts/88_patch_alignment.py movie field.tif --out patch_scores.parquet
```
