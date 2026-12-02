"""Evaluate same-cell forecast updates and transfer the frozen shape models to doxorubicin."""

import argparse
import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from static2fate.forecast import OUT, ROOT
from static2fate.plate_validation import KEY, MINUTES
from static2fate.timing import load_timing_model, score_timing_tracks

study = importlib.import_module("68_timing_updates")
TABLE = ROOT / "results/tables"


def transfer_predictions():
    root = OUT / "vicar" / "shape_do"
    records = pd.read_parquet(root / "observations.parquet")
    scores = score_timing_tracks(records, load_timing_model())
    base = records.loc[records.minute.eq(0), KEY]
    labels = base.merge(pd.read_parquet(root / "annotations.parquet"), on=KEY, how="left", validate="one_to_one")
    labels["line"] = labels.plate.str.removeprefix("Vicar-")
    grid = labels.merge(pd.DataFrame({"minute": MINUTES}), how="cross")
    pred = grid.merge(
        scores.rename(columns={"score": "shape"}), on=KEY + ["minute"], how="left", validate="one_to_one"
    )
    return pred.assign(
        visible=pred["shape"].notna(),
        known=pred.death_type.isin([1, 2]) & (pred.death_minute > pred.minute),
        by_12h=pred.death_minute.le(720),
    )


def concordance(times, score):
    """Earlier documented death should have higher score. Equal times are incomparable."""
    i, j = np.triu_indices(len(times), k=1)
    dt = times[j] - times[i]
    ds = score[i] - score[j]
    valid = dt != 0
    if not valid.any():
        return np.nan
    aligned = np.sign(dt[valid]) * np.sign(ds[valid])
    return ((aligned > 0) + 0.5 * (aligned == 0)).mean()


def field_metrics(rows, score):
    result = []
    for (line, field), g in rows.groupby(["line", "field"]):
        y = g.by_12h.to_numpy()
        p = g[score].to_numpy()
        if not np.isfinite(p).all():
            raise ValueError(f"missing score for paired comparison in {field}")
        both = len(np.unique(y)) == 2
        result.append(
            dict(
                line=line,
                field=field,
                cells=len(y),
                early=y.sum(),
                auroc=roc_auc_score(y, p) if both else np.nan,
                ap=average_precision_score(y, p) if both else np.nan,
                concordance=concordance(g.death_minute.to_numpy(), p),
                brier=np.mean((p - y) ** 2),
                score_mean=p.mean(),
            )
        )
    return pd.DataFrame(
        result, columns=["line", "field", "cells", "early", "auroc", "ap", "concordance", "brier", "score_mean"]
    )


def attach_score(current, previous, method):
    return current.merge(
        previous.loc[previous.visible, KEY + [method]].rename(columns={method: "retained"}),
        on=KEY,
        how="inner",
        validate="one_to_one",
    )


def paired_effects(subset, a, b, label, minute, metrics=("auroc", "ap", "concordance", "brier")):
    left = field_metrics(subset, a).set_index(["line", "field"])
    right = field_metrics(subset, b).set_index(["line", "field"])
    rows = []
    for metric in metrics:
        diff = (left[metric] - right[metric]).dropna()
        estimates = []
        samples = []
        for line, g in diff.groupby(level="line"):
            # Independent draws by line, shared by both methods within a field.
            rng = np.random.default_rng(42 + sorted(subset.line.unique()).index(line))
            draw = rng.integers(len(g), size=(2000, len(g)))
            bootstrap = g.to_numpy()[draw].mean(axis=1)
            lo, hi = np.percentile(bootstrap, [2.5, 97.5])
            rows.append(
                dict(
                    comparison=label,
                    minute=minute,
                    line=line,
                    metric=metric,
                    fields=len(g),
                    cells=left.loc[g.index, "cells"].sum(),
                    estimate=g.mean(),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
            estimates.append(g.mean())
            samples.append(bootstrap)
        if len(estimates) == 3:
            lo, hi = np.percentile(np.mean(samples, axis=0), [2.5, 97.5])
            rows.append(
                dict(
                    comparison=label,
                    minute=minute,
                    line="equal_line_mean",
                    metric=metric,
                    fields=len(diff),
                    cells=left.loc[diff.index, "cells"].sum(),
                    estimate=np.mean(estimates),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    return rows


def replay(pred, condition):
    primary = "combined" if condition == "st" else "shape"
    methods = study.METHODS if condition == "st" else ["shape"]
    fixed = pred[pred.minute.isin([0, 120, 240, 360]) & pred.visible & pred.known & pred.death_minute.gt(360)]
    common = fixed.groupby(KEY).size()
    common = common[common == 4].reset_index()[KEY]
    metrics, comparisons, coverage = [], [], []
    for t, frame in pred.groupby("minute", sort=True):
        active = frame[frame.visible & frame.known]
        for line, g in frame.groupby("line"):
            known = g.known
            coverage.append(
                dict(
                    minute=t,
                    line=line,
                    baseline_tracks=len(g),
                    observed=g.visible.sum(),
                    documented_deaths_by_cutoff=(g.death_type.isin([1, 2]) & g.death_minute.le(t)).sum(),
                    subsequent_documented_deaths=known.sum(),
                    missing_measurement=(known & ~g.visible).sum(),
                    scored_known=(known & g.visible).sum(),
                    early=(known & g.visible & g.by_12h).sum(),
                )
            )
        cohorts = {"available": active}
        if t in [0, 120, 240, 360]:
            cohorts["fixed"] = active.merge(common, on=KEY, validate="one_to_one")
        for cohort, group in cohorts.items():
            for method in methods:
                metrics.append(field_metrics(group, method).assign(minute=t, method=method, cohort=cohort))
        if t > 0:
            previous = pred[pred.minute.eq(t - 30)]
            pair = attach_score(active, previous, primary)
            comparisons.extend(paired_effects(pair, primary, "retained", "update_vs_previous_30min", t))
        if t == 360:
            pair = attach_score(active, pred[pred.minute.eq(120)], primary)
            comparisons.extend(paired_effects(pair, primary, "retained", "6h_vs_retained_2h", t))
            if condition == "st":
                for a, b, name in [
                    ("matched_train_6h", "matched_train_2h", "6h_vs_2h_same_training_cells"),
                    ("combined", "nuclear", "add_cell_shape"),
                    ("combined", "latest", "history_vs_latest_image"),
                    ("combined", "shape", "add_nuclear_measurements"),
                ]:
                    comparisons.extend(paired_effects(pair, a, b, name, t))
    fields = pd.concat(metrics, ignore_index=True)
    by = ["cohort", "minute", "line", "method"]
    summary = fields.groupby(by, as_index=False).agg(
        cells=("cells", "sum"),
        early=("early", "sum"),
        fields=("field", "size"),
        mixed_fields=("auroc", "count"),
        auroc=("auroc", "mean"),
        ap=("ap", "mean"),
        concordance=("concordance", "mean"),
    )
    # Probability errors weight each cell once; ranking weights comparable fields equally.
    weighted = fields.assign(brier_sum=fields.brier * fields.cells, score_sum=fields.score_mean * fields.cells)
    totals = weighted.groupby(by, as_index=False)[["brier_sum", "score_sum"]].sum()
    summary = summary.merge(totals, on=by, validate="one_to_one")
    summary["brier"] = summary.pop("brier_sum") / summary.cells
    summary["mean_score"] = summary.pop("score_sum") / summary.cells
    summary["observed"] = summary.early / summary.cells
    return fields, summary, pd.DataFrame(comparisons), pd.DataFrame(coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["st", "do"])
    condition = parser.parse_args().condition
    if condition == "st":
        pred = pd.read_parquet(study.WORK / "held_line_predictions.parquet")
    else:
        pred = transfer_predictions()
        study.WORK.mkdir(exist_ok=True, parents=True)
        pred.to_parquet(study.WORK / "held_treatment_predictions.parquet", index=False)
    fields, summary, effects, coverage = replay(pred, condition)
    fields.to_parquet(study.WORK / f"{condition}_field_metrics.parquet", index=False)
    for name, table in [("landmarks", summary), ("effects", effects), ("coverage", coverage)]:
        table.to_csv(TABLE / f"timing_{condition}_{name}.csv", index=False)


if __name__ == "__main__":
    main()
