# How much of the two-hour Annexin V signal is shared by cells in the same field?

The 3,069 endpoint-labelled treated cells in the held-out wells gave 104,878 positive–negative pairs within a well. Comparing the two-hour history model with the baseline-image model, the history model ordered more pairs correctly both within a single microscope field and across different fields of the same well. A new model trained exclusively on same-field pairs produced little further improvement. [Original landmark experiment](warning_transfer.md)

## Decomposing the existing result

Each well's AUROC is the fraction of all possible positive–negative pairs correctly ordered, with half credit for ties. We partitioned those pairs by field identity and retained the original equal weight for each of the 15 wells. Of all pairs, 35,671 came from the same field and 69,207 spanned different fields of the same well. The same-field share averaged 35.0% across wells.

| History minus baseline | Increment in AUROC | 95% well-bootstrap interval |
|---|---:|---:|
| All pairs within a well | +0.0315 | +0.0174 to +0.0462 |
| Same-field pairs, each pair weighted equally within a well | +0.0276 | +0.0080 to +0.0469 |
| Different-field pairs, each pair weighted equally within a well | +0.0337 | +0.0200 to +0.0489 |
| Same-field comparisons, each mixed-class field weighted equally within a well | +0.0212 | −0.0157 to +0.0542 |

After weighting by each kind of pair's actual frequency within each well, same-field comparisons contributed +0.0092 of the overall +0.0315 gain. Different-field comparisons contributed +0.0223. The lower precision of the equal-field estimate matters. A field with very few stain-positive cells receives as much weight there as a field with many comparable cells. Fields with a single endpoint class can contribute to across-field comparisons only. The decomposition cannot distinguish biological from optical differences between fields. [Pair counts and rankings by well](../results/tables/annexin_field_pairs.csv)

## Training a same-field ranker

As an exploratory comparison, we trained a regularized linear model on the feature difference between each stain-positive cell and each stain-negative cell from the same development field. Each order of the pair was represented. Each mixed-class training field had equal total weight. The sum of the training weights matched the number of eligible development cells, and the regularization parameter was fixed at 0.1. Only the original training cells determined imputation, scaling and coefficients. A constant within-field dose cancels when comparing two cells. The model outputs a ranking score.

| Two-hour model | Mean within-well AUROC | Mean equal-field AUROC |
|---|---:|---:|
| Original logistic regression | 0.610 | 0.607 |
| Trained on pairs from the same field | 0.604 | 0.611 |

The paired training objective changed equal-field AUROC by +0.004 (95% interval −0.012 to +0.021) and within-well AUROC by −0.006 (−0.014 to +0.004). Retain the original regression as the reference. All intervals resample wells within dose with fixed predictions (2,000 replicates, seed 42). The experiment covers the same single HeLa plate and endpoint-selected cells as the original two-hour analysis. [Paired comparisons](../results/tables/annexin_field_effects.csv)

Reproduce from the processed HeLa track and endpoint tables with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --offline --frozen scripts/63_annexin_field_audit.py`.
