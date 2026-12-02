# An independent test of the nuclear warning

We replayed the frozen HeLa warning on microscopy from a second laboratory. Across 21 fields and three prostate cell lines, **601 cells could be matched at baseline. The relative-marker model issued zero first alerts in six hours. Twelve matched cells had a death annotated by the source during that interval.** The pipeline recorded no nuclear-threshold crossings, so sensitivity for its original morphological target is undefined in these fields. The independent death annotations give a different, directly observable test of what the warning can tell us about fate.

The seven DU-145 fields also allowed a check later in treatment. **From hours 12 to 18 the source annotated 96 deaths among 245 matched cells. Ninety-five had a measured decision frame 30–60 minutes before death. None received a warning.** The annotated cases included 52 type-1 apoptotic and 44 type-2 lytic deaths. The shortfall extends to cells that were still being measured.

![Independent-field Hoechst images, whole-cell masks and accepted nuclear measurements](../results/figures/vicar_nuclei.png)

Field one of each cell line is shown at the opening and end of the indicated window. Each column uses the opening frame’s display scale. Original images, masks and annotations by Tomáš Vicar, Martina Raudenská, Jaromír Gumulec, Michal Masarik and Jan Balvan, licensed under CC BY 4.0. The figure adds segmentation overlays and rescales intensity for display. [Fluorescence dataset, DOI 10.5281/zenodo.4531900](https://doi.org/10.5281/zenodo.4531900) · [Tracking and annotations, DOI 10.5281/zenodo.2601562](https://doi.org/10.5281/zenodo.2601562) · [License](https://creativecommons.org/licenses/by/4.0/)

## What transferred

Vicar et al. imaged three prostate cell lines under 500 nM staurosporine at three-minute intervals. We took every tenth frame, used their whole-cell masks to preserve cell IDs, and measured nuclear area and native mean Hoechst with the project's classical segmenter. Its spatial parameters were converted to the external pixel size. A nucleus needed at least 60% overlap with one published cell. Cases with two qualifying nuclei sharing an identity were discarded for that frame. The stricter 80% matching check was specified before scoring. Time is measured from the first recorded image. The exact delay from drug addition is unknown. The cell lines, instrument, segmentation conditions and dose all differ from the HeLa experiments. [Original study, DOI 10.1038/s41598-020-58474-w](https://doi.org/10.1038/s41598-020-58474-w) · [Protocol and decision timeline](external_warning_protocol.md)

For a warning, the cell needs a baseline and a current observation. The primary metric counts its first alert if the next 30- or 60-minute measurement first shows nuclear area below half baseline and Hoechst above twice baseline. We used the frozen relative-marker candidate (threshold 0.452587) because native intensity units differ between cameras. Model coefficients and thresholds were untouched. Death timing was assessed separately on the source's native three-minute annotation clock. A timely death warning had to precede a documented death by 30–60 minutes. [HeLa model and original target](warning_transfer.md)

| Cell line and recording window | Baseline nuclei segmented | Published baseline cell IDs | Uniquely matched | Measured at end | Measured crossings | First alerts | Matched annotated deaths | Deaths with a decision frame 30–60 min before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DU-145, 0–6 h | 385 | 257 | 237 | 228 | 0 | 0 | 0 | 0 |
| LNCaP, 0–6 h | 343 | 236 | 195 | 183 | 0 | 0 | 7 | 5 |
| PNT1A, 0–6 h | 300 | 184 | 169 | 162 | 0 | 0 | 5 | 3 |
| DU-145, 6–12 h | 370 | 257 | 247 | 239 | 0 | 0 | 19 | 19 |
| DU-145, 12–18 h | 381 | 257 | 245 | 244 | 0 | 0 | 96 | 95 |

Among the 677 published baseline cell IDs at the start of recording, 17 had a documented death in the first six hours. Twelve entered the matched cohort. In the 12–18 h DU-145 window, 96 of 102 documented deaths entered it. Each later window restarted the model using its first observed image as baseline. These exploratory windows contain overlapping cell identities and should be read separately. The seven fields per condition do not establish between-chamber variability. [Initial replay by field](../results/tables/vicar_warning.csv) · [Later replay by field](../results/tables/vicar_later_warning.csv) · [Frame-by-frame matching](../results/tables/vicar_coverage.csv)

The 80% overlap requirement produced the same zero crossings and zero relative-model alerts in every window. The absolute-marker candidate used area converted to development pixels, the published dose and native camera counts. It issued one unverifiable early alert in DU-145 at 60% overlap and no others. Camera gains are uncalibrated. [Frozen-model comparisons](../results/tables/vicar_warning.csv)

## Which part of the rule failed?

During the first six hours, 19 of 601 matched nuclei ever fell below half their baseline area, and nine ever exceeded twice their baseline native intensity. None met both conditions in the same measured frame. In each later DU-145 window, **neither component crossed its own threshold in any matched cell**.

The camera background was substantial. Median background outside both the cell masks and detected nuclei was 111–112 native intensity units, compared with median baseline nuclear signals of 196–210. As an exploratory check, we subtracted the median background measured separately in each frame. This changed the measurements defining both the model input and the crossing label. Four early DU-145 cells now crossed both thresholds. None received a timely warning and that group had no annotated deaths in those six hours. The later DU-145 windows still recorded zero crossings. This makes camera offset relevant to measurement transfer but insufficient to explain the missed later deaths. [Individual marker counts and background sensitivity](../results/tables/vicar_marker_components.csv)

We also kept the **original first image as the reference for the entire 18-hour DU-145 record**. Of 237 original matches, 234 were measured at 18 h and 111 had a documented death by then. Native counts still yielded zero crossings. With background subtraction, 22 cells crossed by 18 h and seven of the 111 documented deaths had a crossing at or before death. Thus the original negative result also holds with a continuous baseline on native measurements. The corrected crossing is a different endpoint and did not receive a new fit or threshold. [Continuous-baseline check](../results/tables/vicar_cumulative_markers.csv)

## Can two hours of images predict the timing of a documented death?

We fitted separate models to a directly observed endpoint. At the two-hour landmark, restrict the comparison to cells with a documented death later in the source movie. Predict death by hour 12, using cells with a documented later death as the other class. This measures timing among eventually dying cells. The source combines surviving and ambiguous cases under code 3, so those cases were excluded. The protocol was fixed before fitting these timing models, after seeing the original six-hour warning results.

Each experiment trained on two entire cell lines and tested on the third. The baseline regression received area and raw nuclear Hoechst from the opening image. The history regression received the latest values at two hours and their changes from baseline and the preceding frame. Imputation and standardization used training cells only. All three methods scored the same cells within each eligible held-out field. The metric is mean field AUROC, with equal weight per mixed-class field.

| Held-out line | Documented deaths by 12 h / later among eligible cases | Fields with both classes | Frozen warning score | Baseline image | Two-hour history (95% interval) |
|---|---:|---:|---:|---:|---:|
| DU-145 | 19 / 209 | 6 of 7 | 0.481 | 0.498 | 0.559 (0.377–0.729) |
| LNCaP | 46 / 110 | 7 of 7 | 0.369 | 0.471 | 0.622 (0.494–0.772) |
| PNT1A | 140 / 11 | 6 of 7 | 0.496 | 0.531 | 0.637 (0.540–0.747) |

History improved the point estimate over the opening image by 0.061, 0.151 and 0.106 AUROC, respectively. The paired intervals were −0.091 to +0.253, approximately 0.000 to +0.336, and −0.095 to +0.291. Especially in PNT1A, a small number of cases on one side of the timing boundary limits precision. Intervals resampled held-out fields with fixed model predictions (2,000 replicates, seed 42). This experiment supports using direct death timing as a benchmark. It leaves considerable uncertainty about the predictive value of two nuclear markers across cell populations. [Cross-line metrics](../results/tables/vicar_death_timing.csv) · [Per-field counts and scores](../results/tables/vicar_death_fields.csv)

The complementary audit on the original HeLa plate found that measured history improved Annexin V ranking within as well as across microscope fields, and that training directly on field-matched pairs gave little additional benefit. [HeLa field audit](annexin_field_audit.md)

The follow-up paired each cell’s six-hour forecast with the forecast it received at two hours, then tested whole-cell shape and measured caspase-3/7 under a second treatment. [Sequential timing and treatment transfer](dynamic_timing.md)

## Reproduction

From the repository root, the following commands fetch the selected samples from public Zenodo archives, replay the frozen models, and reproduce the tables and figure. Script 61 uses byte ranges, caches complete field files and checks that the server honored the requested ranges. The 28 local sample files together occupy about 128 MiB. All model fitting and scoring here use CPU. Each replay writes marker tracks and first alerts under `results/observed/vicar/`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --frozen scripts/61_vicar_subset.py
uv run --frozen scripts/61_vicar_subset.py --later-du145
uv run --offline --frozen scripts/62_vicar_replay.py
uv run --offline --frozen scripts/62_vicar_replay.py --later-du145
uv run --offline --frozen scripts/64_vicar_figure.py
uv run --offline --frozen scripts/65_vicar_markers.py
uv run --offline --frozen scripts/66_vicar_death_timing.py
```
