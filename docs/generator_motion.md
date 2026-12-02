# Does motion-guided attention improve the generated movie?

**Keep the generator's existing attention setting.** In two held-out comparisons covering 60 HeLa cells, shifting attention in the direction a peripheral cell had been moving gave almost the same video error as the original adapter. Tracking did provide a measurable half-hour advantage for predicting a neighbor's *position*. That advantage diminished by one hour and extrapolating the last movement for four hours made the position estimate worse. [Protocol and ordering of decisions](generator_motion_protocol.md)

![Observed HeLa crop, two generated forecasts and the measured future beside comparisons of position and image errors](../results/figures/generator_motion.png)

The images show the first selected cell of the first field in the neighbor-positive test (E-06_F0001_162, first draw). The yellow outline marks the region selected from the observed 2.5 h image, shown at the same crop coordinates in all panels. All four images use the project's opening-frame intensity scale. On the lower plots, negative differences favor using the measured motion. Intervals describe paired variation across wells for positions and fields for generated images. The images are from the S-BIAD2515 HeLa plate. [BioImage Archive acquisition](https://www.ebi.ac.uk/biostudies/BioImages/studies/S-BIAD2515) · [Way lab analysis, DOI 10.5281/zenodo.17419412](https://doi.org/10.5281/zenodo.17419412)

## Test inside the generator

The existing trained adapter reads a 3 × 3 neighborhood in the preceding and following generated feature maps. We shifted its preference for nearby sites using the last two observed Hoechst crops. For each grid site outside the central 64 × 64 pixels, we matched a 17-pixel patch backward from 2 h into 1.5 h using the previously tested correlation rule. The direction from its earlier location to the latest observation formed the forward displacement. We limited it to one feature-map site per axis, equivalent to eight native pixels. The two temporal directions use opposite shifts. Sites in the focal center retain zero displacement. All generator, adapter and autoencoder weights were frozen. [Observed-image alignment study](patch_alignment.md) · [Adapter implementation](../src/static2fate/neighborhood.py)

The 36 cells came from 12 fields in four held-out row-E wells. Each of two draws used the same noise and sampled fate across all guidance conditions. The C/D classifier used measurements through the forecast time and dose. All seven generated frames from 3 to 6 h were compared with the same cell's measured future. The primary metric was mean absolute error (MAE) across the three fluorescence channels outside the central square, excluding pixels beyond the field boundary. Errors use the 0–255 image scale before quantizing generated values. Fields and wells received equal weight. [Field and horizon results](../results/tables/generator_motion_fields.csv)

| Two-hour forecast | Peripheral MAE ↓ | Central MAE ↓ |
|---|---:|---:|
| Original neighborhood adapter | 20.91588 | 34.34057 |
| Image-guided adapter | 20.91580 | 34.34041 |
| Reversed image guidance | 20.91577 | 34.33982 |
| Copy the latest observation | 20.90636 | 31.94724 |

The paired peripheral error difference was −0.00007 against the original (95% interval −0.00057 to +0.00041) and +0.00003 against reversal (−0.00071 to +0.00085). Both adjusted p-values were 1.00. The proposed displacement was nonzero at 83.5% of peripheral sites and averaged 5.29 native pixels per half-hour, yet the generated periphery changed by only 0.020 intensity units on average. The frozen adapter responded weakly to the new preference. The earlier saved two-draw nuclear-area errors agreed with the recomputed original control to within 0.5 square pixels across all 252 cell/time comparisons. [Paired image differences](../results/tables/generator_motion_effects.csv) · [Observed motion per field](../results/tables/generator_motion_observed_flow.csv)

## How far does a neighbor's movement persist?

At 2 h only seven peripheral focal-neighbor pairs appeared in the random 36-cell video sample. We therefore specified a separate position test on the 15 positive-dose wells outside all four model-development doses. Across 59 fields, 2,519 focal nuclei had at least one nearby peripheral neighbor tracked at 1.5 and 2 h, giving 3,051 directed pairs. We issued forecasts using those observations. We scored a pair at a future time when the tracker still located both cells. A neighbor could move outside the initial crop and still contribute if both identities remained tracked in the field. [Coverage by field and horizon](../results/tables/peripheral_motion_coverage.csv)

| Forecast horizon from 2 h | Pairs still observed | Keep relative position | Extrapolate image match | Extrapolate tracked displacement |
|---|---:|---:|---:|---:|
| 30 min | 2,374 | 21.32 px | 21.93 px | **20.18 px** |
| 1 h | 2,089 | 35.03 px | 36.78 px | 34.90 px |
| 4 h | 1,282 | **72.37 px** | 90.79 px | 95.76 px |

Distances are errors in the position of one neighbor relative to its focal nucleus. Each focal cell contributes its mean over reached neighbors, then fields and wells are averaged equally. At 30 minutes the tracked estimate lowered error by 1.14 pixels (95% interval 0.81–1.51). The image match increased error by 0.61 pixels (0.42–0.80). Both primary comparisons had adjusted p < 0.001. At one hour the tracked difference was −0.13 pixels (−0.60 to +0.34). As a retrospective check, the image match reduced error by 1.81 pixels when reconstructing the *preceding* observed step. This helps explain why better patch correspondence across existing images can coexist with poor extrapolation. Tracker identities supply the reference here and late missing pairs limit the population represented at four hours. [Paired well effects](../results/tables/peripheral_motion_effects.csv) · [Estimates in each well](../results/tables/peripheral_motion_wells.csv)

## A half-hour video forecast with a visible neighbor

The position result motivated a final test aimed at the conditions most favorable to the idea. We selected 24 different cells from the original twelve generator-test fields, using only the two observed tracking times at 2 and 2.5 h to identify at least one peripheral neighbor before sampling. The existing cohort was originally assembled from endpoint-tracked focal cells. The first generated frame was now just 30 minutes ahead. We used the actual tracked relative displacement of each neighbor, capped at eight pixels per axis. The shift was strongest within eight pixels of a neighbor and tapered to zero by 24 pixels. A reversed guide and an image guide with the same taper served as controls. We also used the same motion to warp the last real image directly. [Follow-up design](generator_motion_protocol.md#short-horizon-generator-test-with-visible-neighbors)

| Forecast for hour 3 | MAE in the region occupied by neighbors at issue time ↓ |
|---|---:|
| Original neighborhood adapter | 44.744 |
| Tracked guidance | **44.723** |
| Reversed tracked guidance | 44.753 |
| Image guidance with the same spatial taper | 44.742 |
| Copy latest image | 50.937 |
| Move the latest image using tracked velocity | 45.999 |

Against the original generator, tracked guidance changed MAE by −0.021 (95% interval −0.048 to +0.001). Against reversed guidance it changed MAE by −0.030 (−0.068 to +0.005). Both adjusted p-values were 0.365. Moving the latest image directly gave a larger difference against copying, −4.94 (−10.11 to +0.46), with an interval spanning zero. The primary comparison includes all 24 crops and all 28 issue-time neighbors. A separate analysis centered the evaluation patches on the neighbors' *observed future* locations. Only nine neighbors in eight crops were still observed in the target crop periphery. Those data provide little precision about reconstruction at the neighbor's destination. [All paired comparisons](../results/tables/tracked_generator_effects.csv) · [Neighbor and pixel coverage](../results/tables/tracked_generator_coverage.csv)

## Interpretation and reproduction

These experiments distinguish three uses of motion. Local matching can recover which cell occupied an observed patch. A measured centroid displacement can help estimate the next relative position over a short interval. Shifting the distance preference in this frozen generator produced too little improvement to enable it by default. The results are specific to this adapter, this plate and the observed cutoffs. The supplied inference option supports research on other checkpoints.

All primary comparisons were fixed before scoring their respective candidates. The two follow-ups were motivated by earlier results. Intervals used 2,000 paired bootstrap draws with seed 42. The video tests resampled fields within well and used exact field sign flips. The additional position study resampled wells within dose and used exact well sign flips. Each experiment adjusted its two primary p-values using Benjamini–Yekutieli. Repeated cells, sites, frames and noise draws did not count as independent replicates. The generator test wells had been evaluated in earlier project work. All 15 extra wells share this plate and were used only for the position experiment. [Full protocol](generator_motion_protocol.md)

The local inputs are the first-image-scaled crop cache, track tables, opening and two-hour Hoechst images, three-class generator, its autoencoder and the previously fitted neighbor-adapter weights. Five file hashes identify the checkpoint, settings and adapter. Each GPU inference call handles one clip. The Mac run was split by field and used MPS for inference only. The driver reported about 1.15 GiB allocated at the end of the first experiment's field jobs. These readouts are snapshots rather than a GPU peak measurement. All scoring and position analyses ran on CPU. [Earlier model preparation](observed_forecasts.md#reproduction-and-compute)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
for field in E-{06,07,08,09}_F000{1,2,3}; do
  uv run --offline --frozen scripts/92_generator_motion.py --device mps --fields "$field"
done
uv run --offline --frozen scripts/93_generator_motion_audit.py --device mps
uv run --offline --frozen scripts/94_peripheral_motion_transfer.py
for field in E-{06,07,08,09}_F000{1,2,3}; do
  uv run --offline --frozen scripts/95_tracked_generator.py --device mps --fields "$field"
done
uv run --offline --frozen scripts/96_tracked_generator_audit.py --device mps
uv run --offline --frozen scripts/97_generator_motion_figure.py --device mps
uv run --offline --frozen pytest -q
```

For direct integration, the optional `neighbor_motion` argument to `sample_video` accepts a tensor of shape (batch, 2, height, width) at the second encoder stage, in row/column order and feature-site units. The same field guides both classifier-free branches. The default uses the original unshifted distances and existing checkpoints load their original parameters. [Sampler](../src/static2fate/video.py) · [Motion estimation](../src/static2fate/generator_motion.py)
