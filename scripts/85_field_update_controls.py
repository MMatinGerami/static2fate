"""Audit field-wide mean preservation and frozen transfer to terminal Annexin V."""

import importlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from static2fate.field_normalization import FIELD_MODELS, preserve_opening_mean
from static2fate.forecast import DATA
from static2fate.nuclear_tracking import with_hoechst_percentile
from static2fate.plate_validation import KEY, MARKERS
from static2fate.timing import load_timing_model, score_timing_tracks

audit = importlib.import_module("84_field_normalization_audit")
annexin = importlib.import_module("59_warning_annexin")
METHODS = [
    "opening",
    "updated",
    "field_opening",
    "field_update",
    "opening_field_mean",
    "mean_preserved_update",
]


def reconciled(issued):
    scored = preserve_opening_mean(issued)
    reached = scored[scored.field_update.notna()]
    means = reached.astype({"opening": float}).groupby(KEY[:-1])[["opening", "mean_preserved_update"]].mean()
    np.testing.assert_allclose(means.opening, means.mean_preserved_update, atol=1e-12, rtol=0)
    return scored


def treatment_controls():
    summaries, effects = [], []
    for condition in ["do", "bp"]:
        raw = pd.read_parquet(audit.study.WORK / (condition + "_issued.parquet"))
        issued = reconciled(raw)
        known = audit.load_cases(condition)[KEY + ["line", "by_12h", "death_minute"]]
        cases = known.merge(issued, on=KEY, how="left", validate="one_to_one")
        _, summary = audit.summarize_cases(cases, METHODS)
        summaries.append(summary.assign(condition=condition))
        for base in ["opening", "field_update", "opening_field_mean"]:
            delta = audit.metrics.paired_effects(
                cases,
                "mean_preserved_update",
                base,
                "mean_preserved_update_vs_" + base,
                120,
                metrics=["auroc", "brier"],
            )
            effects.extend(dict(**row, condition=condition) for row in delta)
    pd.concat(summaries).to_csv(audit.TABLE / "field_update_summary.csv", index=False)
    pd.DataFrame(effects).to_csv(audit.TABLE / "field_update_effects.csv", index=False)


def hela_predictions(target):
    models = dict(opening=audit.study.replay.OPENING, updated=audit.study.replay.NUCLEAR, **FIELD_MODELS)
    models = {k: load_timing_model(v) for k, v in models.items()}
    results = []
    for (plate, well, field), group in target.groupby(KEY[:-1]):
        detections = pd.read_parquet(
            DATA.parent / "tracks" / (field + ".parquet"),
            columns=["frame", "particle", "label", *MARKERS],
            filters=[("frame", ">=", 1), ("frame", "<=", 5)],
        )
        records = with_hoechst_percentile(
            detections.assign(
                plate=plate,
                well=well,
                field=field,
                track=field + "_" + detections.particle.astype(str),
                minute=30 * (detections.frame - 1),
            )
        )
        issued = records.loc[records.minute.eq(0), KEY]
        for name, model in models.items():
            score = score_timing_tracks(records, model)[KEY + ["score"]].rename(columns={"score": name})
            issued = issued.merge(score, on=KEY, how="left", validate="one_to_one")
        scored = reconciled(issued)
        results.append(group.merge(scored, on=KEY, how="left", validate="one_to_one"))
    frame = pd.concat(results, ignore_index=True)
    if frame[METHODS].isna().any().any():
        raise ValueError("the frozen models missed an eligible endpoint-test recipient")
    return frame


def held_annexin():
    eligible, records, cols, ids, doses, labels = annexin.landmark_data()
    reference, n_fit = annexin.direct_forecasts(eligible, records, cols, ids, labels)
    target = reference.loc[
        ~reference.dose_nM.isin(doses) & reference.dose_nM.gt(0), KEY + ["dose_nM", "annexin_history"]
    ]
    if set(target.track) & set(ids):
        raise ValueError("unexpected development tracks among held wells")
    pred = hela_predictions(target)
    labelled = pred.merge(labels, on="track", validate="one_to_one", how="left").dropna(
        subset="annexin_positive"
    )
    if len(pred) != 8300 or len(labelled) != 3069 or labelled.well.nunique() != 15:
        raise ValueError("the held-out treated cohort differs from the original endpoint experiment")
    rows = []
    methods = METHODS + ["annexin_history"]
    for (dose, well, field), g in labelled.groupby(["dose_nM", "well", "field"]):
        y = g.annexin_positive.astype(bool)
        if y.nunique() == 2:
            rows.append(
                dict(
                    dose_nM=dose,
                    well=well,
                    field=field,
                    cells=len(g),
                    **{m: roc_auc_score(y, g[m]) for m in methods},
                )
            )
    sites = pd.DataFrame(rows)
    wells = sites.groupby(["dose_nM", "well"], as_index=False)[methods].mean()
    for a, b in [
        ("field_update", name) for name in ["opening", "updated", "field_opening", "annexin_history"]
    ] + [("mean_preserved_update", "opening"), ("mean_preserved_update", "field_update")]:
        key = a + "_minus_" + b
        wells[key] = wells[a] - wells[b]
        methods.append(key)
    rng = np.random.default_rng(42)
    boot = np.zeros((2000, len(methods)))
    for _, g in wells.groupby("dose_nM"):
        draws = rng.integers(len(g), size=(len(boot), len(g)))
        boot += g[methods].to_numpy()[draws].sum(axis=1)
    low, high = np.percentile(boot / len(wells), [2.5, 97.5], axis=0)
    table = pd.DataFrame(
        dict(method=methods, auroc=wells[methods].mean().to_numpy(), ci_low=low, ci_high=high)
    )
    table.assign(
        wells=len(wells),
        fields=len(sites),
        eligible=len(pred),
        measured=len(labelled),
        ranking_cases=sites.cells.sum(),
        positives=labelled.annexin_positive.sum(),
        reference_fit_cases=n_fit,
    ).to_csv(audit.TABLE / "field_update_annexin.csv", index=False)
    sites.to_csv(audit.TABLE / "field_update_annexin_fields.csv", index=False)


if __name__ == "__main__":
    treatment_controls()
    held_annexin()
