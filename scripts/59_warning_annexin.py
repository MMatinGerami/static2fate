"""Exploratory ranking of terminal Annexin V at a fixed two-hour landmark."""

import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from static2fate.forecast import DATA, ROOT, history_features, linear_model
from static2fate.plate_validation import (
    KEY,
    MARKERS,
    MINUTES,
    load_model,
    observed_tracks,
    score_tracks,
)

LANDMARK = 120
TABLE = ROOT / "results/tables"


DIRECT = ["annexin_two_markers", "annexin_baseline", "annexin_history"]
METHODS = ["locked_score", "limiting_margin", *DIRECT]


def landmark_scores(keys, markers, model):
    frame = list(MINUTES).index(LANDMARK)
    prefix = markers.copy()
    prefix[:, frame + 1 :] = np.nan
    risk = score_tracks(prefix, keys.dose_nM.to_numpy(), model)[0][:, frame]
    active = np.isfinite(risk)
    ratios = np.log2(prefix[active, frame].astype(float) / prefix[active, 0].astype(float))
    margin = (ratios * np.array([-1, 1]) - 1).min(axis=1)
    return keys.loc[active].assign(locked_score=risk[active], limiting_margin=margin)


def landmark_measurements(keys, records, columns):
    grid = pd.MultiIndex.from_frame(keys[KEY])
    frame = list(MINUTES).index(LANDMARK)
    prefix = records[records.minute <= LANDMARK].set_index(KEY + ["minute"])
    return np.stack(
        [
            prefix[col]
            .unstack("minute")
            .reindex(index=grid, columns=MINUTES[: frame + 1])
            .to_numpy(dtype=np.float32)
            for col in columns
        ],
        axis=2,
    )


def direct_forecasts(eligible, records, columns, training_ids, labels):
    """Fit endpoint-specific regressions on development cells under the same landmark eligibility."""
    frame = list(MINUTES).index(LANDMARK)
    panel = landmark_measurements(eligible, records, columns)
    marker = panel[:, :, [columns.index(c) for c in MARKERS]]
    dose = np.log1p(eligible.dose_nM.to_numpy())
    target = eligible.track.map(labels.set_index("track").annexin_positive)
    train = eligible.track.isin(training_ids).to_numpy() & target.notna().to_numpy()
    if not train.any() or target[train].nunique() != 2:
        raise ValueError("two Annexin V classes required in eligible development tracks")
    result = eligible.copy()
    designs = [
        history_features(marker, frame),
        history_features(panel, 0, history=False),
        history_features(panel, frame),
    ]
    for name, features in zip(DIRECT, designs, strict=True):
        x = np.column_stack([dose, features])
        fitted = linear_model(x[train], target[train].to_numpy(dtype=bool))
        result[name] = fitted.predict_proba(x)[:, 1]
    return result, int(train.sum())


def rank_sites(eligible, labels, by):
    df = eligible.merge(labels, on="track", validate="one_to_one", how="left")
    rows = []
    for site, group in df.groupby(by):
        measured = group.dropna(subset=["annexin_positive"])
        y = measured.annexin_positive.to_numpy(dtype=bool)
        row = dict(
            **dict(zip(by, site, strict=True)),
            eligible=len(group),
            measured=len(y),
            positive=y.sum(),
            prevalence=y.mean() if len(y) else np.nan,
        )
        for name in METHODS:
            values = measured[name]
            row[name + "_auroc"] = roc_auc_score(y, values) if np.unique(y).size == 2 else np.nan
            row[name + "_ap"] = average_precision_score(y, values) if np.unique(y).size == 2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_wells(wells):
    rows = []
    for label, group in [("treated", wells[wells.dose_nM > 0]), ("vehicle", wells[wells.dose_nM == 0])]:
        valid = group.dropna(subset=["locked_score_auroc", "limiting_margin_auroc"]).copy()
        metrics = ["prevalence"] + [f"{method}_{m}" for method in METHODS for m in ["ap", "auroc"]]
        for a, b in [
            ("locked_score", "limiting_margin"),
            ("annexin_history", "annexin_baseline"),
            ("annexin_history", "annexin_two_markers"),
            ("annexin_history", "locked_score"),
        ]:
            for m in ["ap", "auroc"]:
                key = f"{a}_minus_{b}_{m}"
                valid[key] = valid[f"{a}_{m}"] - valid[f"{b}_{m}"]
                metrics.append(key)
        if valid.empty:
            continue
        rng = np.random.default_rng(42)
        total = np.zeros((2000, len(metrics)))
        for _, g in valid.groupby("dose_nM"):
            sampled = rng.integers(len(g), size=(len(total), len(g)))
            total += g[metrics].to_numpy()[sampled].sum(axis=1)
        intervals = np.percentile(total / len(valid), [2.5, 97.5], axis=0)
        for i, metric in enumerate(metrics):
            rows.append(
                dict(
                    group=label,
                    metric=metric,
                    estimate=valid[metric].mean(),
                    ci_low=intervals[0, i],
                    ci_high=intervals[1, i],
                    wells=len(valid),
                    total_wells=len(group),
                    eligible=group.eligible.sum(),
                    endpoint_measured=group.measured.sum(),
                    endpoint_positive=group.positive.sum(),
                    ranking_cells=valid.ranking_cells.sum(),
                    ranking_sites=valid.ranking_sites.sum(),
                )
            )
    return pd.DataFrame(rows)


def landmark_data():
    with np.load(DATA / "cohort.npz") as dev:
        train_doses, training_ids, columns = np.unique(dev["dose"]), dev["track"], dev["columns"].tolist()
    records = importlib.import_module("57_warning_transfer").plate_records(columns, last_frame=5)
    keys, markers = observed_tracks(records)
    eligible = landmark_scores(keys, markers, load_model())
    labels = pd.read_parquet(DATA.parent / "fate_labels.parquet", columns=["track", "annexin_positive"])
    return eligible, records, columns, training_ids, train_doses, labels


def main():
    eligible, records, columns, training_ids, train_doses, labels = landmark_data()
    predictions, nfit = direct_forecasts(eligible, records, columns, training_ids, labels)
    test = predictions[~predictions.dose_nM.isin(train_doses)]
    if set(test.track) & set(training_ids):
        raise ValueError("unexpected development track among held-out wells")
    wells = rank_sites(test, labels, ["well", "dose_nM"]).assign(training_cells=nfit)
    wells.to_csv(TABLE / "locked_warning_annexin_wells.csv", index=False)
    fields = rank_sites(test, labels, ["well", "dose_nM", "field"])
    fields.to_csv(TABLE / "locked_warning_annexin_fields.csv", index=False)
    score_cols = [f"{method}_{m}" for method in METHODS for m in ["auroc", "ap"]]
    # Give each mixed-class field equal weight within its well, then each well equal weight.
    mixed = fields.dropna(subset=["locked_score_auroc"])
    within_field = wells.drop(columns=score_cols + ["prevalence"]).merge(
        mixed.groupby(["well", "dose_nM"], as_index=False)[score_cols + ["prevalence"]].mean(),
        on=["well", "dose_nM"],
        how="left",
        validate="one_to_one",
    )
    field_counts = mixed.groupby(["well", "dose_nM"], as_index=False).agg(
        ranking_cells=("measured", "sum"), ranking_sites=("field", "size")
    )
    within_field = within_field.merge(field_counts, on=["well", "dose_nM"], how="left", validate="one_to_one")
    wells = wells.assign(ranking_cells=wells.measured, ranking_sites=1)
    summary = pd.concat(
        [
            summarize_wells(wells).assign(ranking_unit="well"),
            summarize_wells(within_field).assign(ranking_unit="field"),
        ],
        ignore_index=True,
    )
    summary.to_csv(TABLE / "locked_warning_annexin.csv", index=False)


if __name__ == "__main__":
    main()
