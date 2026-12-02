"""Predict a documented death by 12 hours from two hours of images, holding out each cell line."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from static2fate.forecast import OUT, ROOT, history_features, linear_model
from static2fate.plate_validation import (
    KEY,
    RELATIVE_MODEL,
    load_model,
    observed_tracks,
    score_tracks,
)

TABLE = ROOT / "results/tables"
METHODS = ["frozen_condensation", "baseline", "history"]


def landmark(records, truth):
    keys, markers = observed_tracks(records[records.minute <= 120])
    frozen = score_tracks(markers, keys.dose_nM.to_numpy(), load_model(RELATIVE_MODEL))[0][:, 4]
    data = keys.merge(
        truth[KEY + ["line", "death_minute", "death_type"]], on=KEY, how="left", validate="one_to_one"
    )
    observed = np.isfinite(frozen)
    eligible = observed & (data.death_minute.isna() | (data.death_minute > 120)).to_numpy()
    known = eligible & data.death_type.isin([1, 2]).to_numpy() & data.death_minute.gt(120).to_numpy()
    data = data.assign(
        eligible=eligible,
        known=known,
        frozen_condensation=frozen,
        by_12h=(data.death_minute > 120) & (data.death_minute <= 720),
    )
    return data, history_features(markers, 0, history=False), history_features(markers, 4)


def fit_held_lines(data, baseline, history):
    result = data.copy()
    result["baseline"] = np.nan
    result["history"] = np.nan
    for line in result.line.unique():
        train = (result.line != line) & result.known
        test = (result.line == line) & result.eligible
        if result.loc[train, "by_12h"].nunique() != 2:
            raise ValueError(f"training lines for {line} lack both timing classes")
        for method, x in [("baseline", baseline), ("history", history)]:
            model = linear_model(x[train], result.loc[train, "by_12h"])
            result.loc[test, method] = model.predict_proba(x[test])[:, 1]
    return result


def evaluate(pred):
    rows = []
    for (line, field), group in pred.groupby(["line", "field"]):
        g = group[group.known]
        y = g.by_12h.to_numpy()
        row = dict(
            line=line,
            field=field,
            baseline_cells=len(group),
            eligible=int(group.eligible.sum()),
            known=len(g),
            by_12h=int(y.sum()),
            later=int((~y).sum()),
        )
        for method in METHODS:
            row[method + "_auroc"] = roc_auc_score(y, g[method]) if len(np.unique(y)) == 2 else np.nan
            row[method + "_ap"] = average_precision_score(y, g[method]) if len(np.unique(y)) == 2 else np.nan
        rows.append(row)
    sites = pd.DataFrame(rows)
    summary = []
    for line, group in sites.groupby("line"):
        g = group.dropna(subset=["history_auroc"]).copy()
        metrics = [name + "_" + m for name in METHODS for m in ["auroc", "ap"]]
        for name in ["baseline", "frozen_condensation"]:
            for m in ["auroc", "ap"]:
                k = f"history_minus_{name}_{m}"
                g[k] = g["history_" + m] - g[name + "_" + m]
                metrics.append(k)
        if g.empty:
            continue
        rng = np.random.default_rng(42)
        draw = rng.integers(len(g), size=(2000, len(g)))
        samples = g[metrics].to_numpy()[draw].mean(axis=1)
        ci = np.percentile(samples, [2.5, 97.5], axis=0)
        for i, k in enumerate(metrics):
            summary.append(
                dict(
                    line=line,
                    metric=k,
                    mixed_fields=len(g),
                    ranked_cells=g.known.sum(),
                    ranked_early_deaths=g.by_12h.sum(),
                    estimate=g[k].mean(),
                    ci_low=ci[0, i],
                    ci_high=ci[1, i],
                )
            )
    return sites, pd.DataFrame(summary)


def main():
    directory = OUT / "vicar" / "from_0h"
    raw = pd.read_parquet(directory / "tracks_overlap60.parquet")
    truth = pd.read_parquet(directory / "first_alerts.parquet").query('overlap == .6 and model == "relative"')
    pred = fit_held_lines(*landmark(raw, truth))
    sites, summary = evaluate(pred)
    pred.to_parquet(directory / "death_timing.parquet", index=False)
    sites.to_csv(TABLE / "vicar_death_fields.csv", index=False)
    summary.to_csv(TABLE / "vicar_death_timing.csv", index=False)


if __name__ == "__main__":
    main()
