"""Fit nested two-hour Annexin V heads on development cells and issue blinded held-dose forecasts."""

import importlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from static2fate.annexin import COLUMNS, MODEL
from static2fate.forecast import DATA, OUT, history_features, linear_model
from static2fate.neighbor_context import INPUTS, LOCAL, MOTION, OWN, local_context
from static2fate.plate_validation import KEY, load_model, observed_tracks
from static2fate.timing import pack_head

landmark = importlib.import_module("59_warning_annexin")
plate_data = importlib.import_module("57_warning_transfer")
WORK = OUT / "neighbor_fate"
NAMES = ["history", "own_motion", "local_context", "neighbor_motion"]


def measure_fields(fields):
    rows = []
    for field in sorted(fields):
        table = pd.read_parquet(
            DATA.parent / "tracks" / (field + ".parquet"), columns=INPUTS, filters=[("frame", "in", [4, 5])]
        )
        snapshot = local_context(table)
        snapshot["track"] = field + "_" + snapshot.particle.astype(str)
        rows.append(snapshot.drop(columns="particle"))
    return pd.concat(rows, ignore_index=True)


def fit_and_issue():
    with np.load(DATA / "cohort.npz") as dev:
        train_ids = dev["track"]
        doses = np.unique(dev["dose"])
        columns = dev["columns"].tolist()
    records = plate_data.plate_records(columns, last_frame=5)
    keys, markers = observed_tracks(records)
    eligible = landmark.landmark_scores(keys, markers, load_model()).reset_index(drop=True)
    panel = landmark.landmark_measurements(eligible, records, columns)
    features = np.column_stack([np.log1p(eligible.dose_nM), history_features(panel, 4)])
    extra = eligible[["track"]].merge(
        measure_fields(eligible.field.unique()), on="track", how="left", validate="one_to_one", indicator=True
    )
    if not extra["_merge"].eq("both").all() or extra["count_log"].isna().any():
        raise ValueError("all eligible forecasts require a current field measurement")
    # Read outcomes for the original development IDs only.
    labels = (
        pd.read_parquet(
            DATA.parent / "fate_labels.parquet",
            columns=["track", "annexin_positive"],
            filters=[("track", "in", train_ids.tolist())],
        )
        .set_index("track")
        .annexin_positive
    )
    target = eligible.track.map(labels)
    train = eligible.track.isin(train_ids) & target.notna()
    held = ~eligible.dose_nM.isin(doses) & eligible.dose_nM.gt(0)
    if (held & train).any() or train.sum() != 2559 or held.sum() != 8300:
        raise ValueError("unexpected treatment-transfer cohort")
    design = np.column_stack([features, extra[OWN + LOCAL + MOTION].to_numpy(dtype=float)])
    end = features.shape[1]
    widths = [end, end + len(OWN), end + len(OWN + LOCAL), design.shape[1]]
    issued = eligible.loc[held, KEY + ["dose_nM"]].copy()
    issued["own_previous"] = extra.loc[held, "own_previous"]
    issued["has_neighbors"] = extra.loc[held, "count_log"].gt(0)
    issued["linked_neighbors"] = extra.loc[held, "relative_step_log"].notna()
    heads = {}
    for method, width in zip(NAMES, widths, strict=True):
        x = features if method == "history" else design[:, :width]
        fit = linear_model(x[train], target[train].to_numpy(dtype=bool))
        issued[method] = fit.predict_proba(x[held])[:, 1]
        heads[method] = pack_head(fit)
        if method == "neighbor_motion":
            imp, scale, reg = fit.named_steps.values()
            z = scale.transform(imp.transform(x[held])) * reg.coef_[0]
            cut = end + len(OWN)
            issued["own_logit"] = z[:, :cut].sum(axis=1) + reg.intercept_[0]
            issued["neighbor_logit"] = z[:, cut:].sum(axis=1)
            np.testing.assert_allclose(
                expit(issued.own_logit + issued.neighbor_logit), issued[method], atol=1e-12, rtol=0
            )
    feature_order = [
        "log1p_dose",
        *[f"{op}_{c}" for op in ["current_log", "change_since_start", "change_last_step"] for c in columns],
        *OWN,
        *LOCAL,
        *MOTION,
    ]
    meta = dict(
        landmark_minutes=120,
        radius_native_pixels=64,
        train_cases=int(train.sum()),
        heads=heads,
        features={name: feature_order[:k] for name, k in zip(NAMES, widths, strict=True)},
    )
    if columns != COLUMNS:
        raise ValueError("unexpected measurement order for the external reference")
    opening = np.column_stack([np.log1p(eligible.dose_nM), history_features(panel, 0, history=False)])
    fit = linear_model(opening[train], target[train].to_numpy(dtype=bool))
    reference = dict(
        schema="static2fate.hela_annexin_2h.v1",
        measurement_columns=COLUMNS,
        minute=120,
        training_cells=int(train.sum()),
        source="10.6019/S-BIAD2515",
        training_doses_nM=doses.tolist(),
        endpoint="terminal Annexin V call",
        heads=dict(opening=pack_head(fit), history=heads["history"]),
    )
    importlib.import_module("68_timing_updates").freeze(reference, MODEL)
    WORK.mkdir(exist_ok=True, parents=True)
    (WORK / "heads.json").write_text(json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n")
    issued.to_parquet(WORK / "issued.parquet", index=False)
    print(
        f"Fitted on {train.sum()} development cases. Issued {len(issued)} forecasts across {issued.well.nunique()} held-out treated wells."
    )


if __name__ == "__main__":
    fit_and_issue()
