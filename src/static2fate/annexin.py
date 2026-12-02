"""Frozen two-hour terminal Annexin V forecasts on compatible HeLa track measurements."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .forecast import ROOT, crossing, history_features
from .plate_validation import KEY, observed_tracks
from .timing import measurement_panel

MODEL = ROOT / "models/hela_annexin_2h_v1.json"
COLUMNS = [
    "area",
    "eccentricity",
    "solidity",
    "hoechst_nuc_mean",
    "hoechst_ring_mean",
    "cl488a_nuc_mean",
    "cl488a_ring_mean",
    "cl488b_nuc_mean",
    "cl488b_ring_mean",
    "cl561_nuc_mean",
    "cl561_ring_mean",
]
HEADS = ("opening", "history")
WITHHELD = ("missing_opening_markers", "observed_crossing", "missing_two_hour_markers")


def reference_model(path=MODEL):
    payload = Path(path).read_bytes()
    model = json.loads(payload)
    if (
        model.get("schema") != "static2fate.hela_annexin_2h.v1"
        or model.get("measurement_columns") != COLUMNS
        or model.get("minute") != 120
        or set(model.get("heads", {})) != set(HEADS)
    ):
        raise ValueError("unexpected two-hour Annexin V model")
    for name in HEADS:
        head = model["heads"][name]
        width = 1 + len(COLUMNS) * (1 if name == "opening" else 3)
        for key in ["impute", "mean", "scale", "coef"]:
            x = np.asarray(head[key], float)
            if x.shape != (width,) or not np.isfinite(x).all():
                raise ValueError("invalid frozen coefficient or transform")
        if np.any(np.asarray(head["scale"]) <= 0) or not np.isfinite(float(head["intercept"])):
            raise ValueError("invalid scaling or intercept")
    return model, hashlib.sha256(payload).hexdigest()


def issue_reference(records, path=MODEL):
    model, digest = reference_model(path)
    prefix = records.loc[records.minute.le(120)]
    keys, _ = observed_tracks(prefix)
    order, panel = measurement_panel(prefix, COLUMNS)
    if not keys[KEY].equals(order[KEY]):
        raise ValueError("inconsistent observation order")
    panel = panel.astype(np.float32)
    _, present, onset = crossing(panel[:, :5])
    status = np.select(
        [~present[:, 0], onset <= 4, ~present[:, 4]],
        WITHHELD,
        default="issued",
    )
    out = keys.assign(status=status, model_sha256=digest)
    eligible = status == "issued"
    for name in HEADS:
        out[name] = np.nan
        if not eligible.any():
            continue
        x = (
            history_features(panel[eligible], 0, history=False)
            if name == "opening"
            else history_features(panel[eligible], 4)
        )
        x = np.column_stack([np.log1p(keys.loc[eligible, "dose_nM"]), x])
        head = model["heads"][name]
        z = (np.where(np.isnan(x), head["impute"], x) - head["mean"]) / head["scale"]
        out.loc[eligible, name] = expit(z @ np.asarray(head["coef"]) + head["intercept"])
    baseline = prefix.loc[prefix.minute.eq(0), KEY]
    return out.merge(baseline, on=KEY, validate="one_to_one")
