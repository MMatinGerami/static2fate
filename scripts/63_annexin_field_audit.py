"""Decompose the two-hour history gain and train directly on within-field cell pairs."""

import importlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from static2fate.forecast import ROOT, history_features

TABLE = ROOT / "results/tables"
METHODS = ["annexin_baseline", "annexin_history", "paired_baseline", "paired_history"]


def concordance(y, score):
    """Number of correctly ordered positive-negative pairs, with half credit for ties."""
    y = np.asarray(y, bool)
    positives = int(y.sum())
    pairs = positives * (len(y) - positives)
    wins = rankdata(score)[y].sum() - positives * (positives + 1) / 2
    return pairs, float(wins)


def audit_well(group):
    mixed = group.dropna(subset=["annexin_positive"])
    total, _ = concordance(mixed.annexin_positive, mixed.annexin_history)
    rows = []
    for method in METHODS:
        _, wins = concordance(mixed.annexin_positive, mixed[method])
        inside, inside_wins = 0, 0
        site_auc = []
        for _, g in mixed.groupby("field"):
            n, w = concordance(g.annexin_positive, g[method])
            inside += n
            inside_wins += w
            if n:
                site_auc.append(w / n)
        rows.append(
            dict(
                method=method,
                cells=len(mixed),
                pairs=total,
                inside_pairs=inside,
                outside_pairs=total - inside,
                within_well=wins / total if total else np.nan,
                within_field_pairs=inside_wins / inside if inside else np.nan,
                between_field_pairs=(wins - inside_wins) / (total - inside) if total > inside else np.nan,
                equal_field_auroc=np.mean(site_auc) if site_auc else np.nan,
                within_contribution=inside_wins / total if total else np.nan,
                between_contribution=(wins - inside_wins) / total if total else np.nan,
            )
        )
    return rows


def pairwise_scores(x, train, labels, fields):
    """Equal total training weight per mixed-class field; feature scaling uses only training cells."""
    scaler = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    scaler.fit(x[train])
    z = scaler.transform(x)
    examples, weights = [], []
    for name in np.unique(fields[train]):
        idx = np.flatnonzero(train & (fields == name))
        pos = idx[labels[idx]]
        neg = idx[~labels[idx]]
        if pos.size and neg.size:
            diffs = (z[pos, None, :] - z[neg][None, :, :]).reshape(-1, z.shape[1])
            examples.append(diffs)
            weights.append(np.full(len(diffs), 1 / len(diffs)))
    if not examples:
        raise ValueError("no mixed-class fields for pairwise training")
    xpair = np.concatenate(examples)
    weight = np.concatenate(weights) * train.sum() / (2 * len(examples))
    reg = LogisticRegression(C=0.1, max_iter=1000, fit_intercept=False)
    reg.fit(np.vstack([xpair, -xpair]), np.repeat([1, 0], len(xpair)), sample_weight=np.tile(weight, 2))
    return reg.decision_function(z)


def summarize(wells):
    comparison = wells.pivot(index=["dose_nM", "well"], columns="method")
    contrasts = [
        ("history minus baseline", "annexin_history", "annexin_baseline"),
        ("paired history minus history", "paired_history", "annexin_history"),
        ("paired history minus paired baseline", "paired_history", "paired_baseline"),
    ]
    rows = []
    for name, a, b in contrasts:
        for metric in [
            "within_well",
            "equal_field_auroc",
            "within_field_pairs",
            "between_field_pairs",
            "within_contribution",
            "between_contribution",
        ]:
            diff = (comparison[metric][a] - comparison[metric][b]).dropna()
            if diff.empty:
                continue
            rng = np.random.default_rng(42)
            samples = np.zeros(2000)
            for _, g in diff.groupby(level="dose_nM"):
                draw = rng.integers(len(g), size=(len(samples), len(g)))
                samples += g.to_numpy()[draw].sum(axis=1)
            lo, hi = np.percentile(samples / len(diff), [2.5, 97.5])
            rows.append(
                dict(comparison=name, metric=metric, estimate=diff.mean(), ci_low=lo, ci_high=hi, wells=len(diff))
            )
    return pd.DataFrame(rows)


def main():
    source = importlib.import_module("59_warning_annexin")
    eligible, records, columns, training_ids, train_doses, labels = source.landmark_data()
    preds, _ = source.direct_forecasts(eligible, records, columns, training_ids, labels)
    panel = source.landmark_measurements(eligible, records, columns)
    target = preds.track.map(labels.set_index("track").annexin_positive)
    train = preds.track.isin(training_ids).to_numpy() & target.notna().to_numpy()
    y = target.eq(True).to_numpy(dtype=bool)
    for name, x in [
        ("paired_baseline", history_features(panel, 0, history=False)),
        ("paired_history", history_features(panel, panel.shape[1] - 1)),
    ]:
        preds[name] = pairwise_scores(x, train, y, preds.field.to_numpy())
    test = preds[~preds.dose_nM.isin(train_doses) & (preds.dose_nM > 0)].merge(
        labels, on="track", how="left", validate="one_to_one"
    )
    wells = []
    for (well, dose), g in test.groupby(["well", "dose_nM"]):
        wells.extend(dict(well=well, dose_nM=dose, **row) for row in audit_well(g))
    frame = pd.DataFrame(wells)
    frame.to_csv(TABLE / "annexin_field_pairs.csv", index=False)
    summarize(frame).to_csv(TABLE / "annexin_field_effects.csv", index=False)


if __name__ == "__main__":
    main()
