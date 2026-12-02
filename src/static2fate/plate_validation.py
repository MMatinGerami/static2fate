"""Apply a locked one-hour nuclear-condensation warning to 30-minute cell tracks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .forecast import ROOT
from .warnings import HORIZON, first_alert, outcomes, two_marker_features

MODEL = ROOT / "models/two_marker_v1.json"
KEY = ["plate", "well", "field", "track"]
MARKERS = ["area", "hoechst_nuc_mean"]
MINUTES = np.arange(0, 361, 30)
FEATURES = [
    "log1p_dose",
    "frame",
    "frame_squared",
    "area_margin",
    "hoechst_margin",
    "area_slope",
    "hoechst_slope",
    "limiting_margin",
    "extrapolation",
    "log1p_area",
    "log1p_hoechst",
    "area_change_from_start",
    "hoechst_change_from_start",
    "area_change_from_previous_frame",
    "hoechst_change_from_previous_frame",
]


RELATIVE_MODEL = MODEL.with_name("relative_markers_v1.json")
RELATIVE_FEATURES = FEATURES[1:9]  # time, signed margins, slopes, limiting and projected margins
SCHEMAS = {"static2fate.two_marker.v1": FEATURES, "static2fate.relative_markers.v1": RELATIVE_FEATURES}


def model_features(markers, dose, schema):
    panel = two_marker_features(markers, dose)
    return panel[:, :, [FEATURES.index(name) for name in SCHEMAS[schema]]]


def load_model(path=MODEL):
    model = json.loads(Path(path).read_text())
    if model["schema"] not in SCHEMAS or model["feature_names"] != SCHEMAS[model["schema"]]:
        raise ValueError("unrecognized two-marker feature contract")
    if model["cutoff_minutes"] != MINUTES[:-HORIZON].tolist() or model["horizon_minutes"] != 30 * HORIZON:
        raise ValueError("model time grid does not match the one-hour warning protocol")
    bounds = np.asarray(model["training_dose_range_nM"], dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] <= bounds[1]:
        raise ValueError("invalid training dose range")
    for key in ["impute", "mean", "scale", "coef"]:
        v = np.asarray(model[key], float)
        if v.shape != (len(model["feature_names"]),) or not np.isfinite(v).all():
            raise ValueError(f"invalid model field {key}")
    if min(model["scale"]) <= 0 or not 0 <= model["threshold"] <= 1 or not np.isfinite(model["intercept"]):
        raise ValueError("invalid model scale, intercept or threshold")
    return model


def observed_tracks(records):
    """Align one or more plates to the 0–360 min grid. Missing observations stay missing."""
    required = KEY + ["minute", "dose_nM", *MARKERS]
    missing = set(required) - set(records)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = records[required].copy()
    if df.empty or df[KEY + ["minute", "dose_nM"]].isna().any().any():
        raise ValueError("each observation needs plate, well, field, track, minute and dose")
    if not df.minute.isin(MINUTES).all():
        raise ValueError("time must be the 0–360 min grid in 30-minute increments")
    if df.duplicated(KEY + ["minute"]).any():
        raise ValueError("duplicate observation at one track and time")
    marker = df[MARKERS].to_numpy(dtype=float)
    if np.isinf(marker).any() or np.any(marker[np.isfinite(marker)] <= 0):
        raise ValueError("use positive area and raw nuclear intensity or missing values")
    if not np.isfinite(df.dose_nM).all() or (df.dose_nM < 0).any():
        raise ValueError("dose_nM must be finite and nonnegative")
    if (df.groupby(["plate", "well"]).dose_nM.nunique() > 1).any():
        raise ValueError("inconsistent staurosporine dose in a well")
    keys = df[KEY + ["dose_nM"]].drop_duplicates().sort_values(KEY, ignore_index=True)
    by_track = pd.MultiIndex.from_frame(keys[KEY])
    panel = np.stack(
        [
            df.pivot(index=KEY, columns="minute", values=c)
            .reindex(index=by_track, columns=MINUTES)
            .to_numpy(dtype=np.float32)
            for c in MARKERS
        ],
        axis=2,
    )
    return keys, panel


def score_tracks(markers, dose, model):
    """Only score baselined, currently observed cells with no measured crossing to date."""
    features = model_features(markers, dose, model["schema"])
    values = np.where(np.isnan(features), np.asarray(model["impute"]), features)
    x = (values - np.asarray(model["mean"])) / np.asarray(model["scale"])
    score = expit(x @ np.asarray(model["coef"]) + model["intercept"])
    present = np.isfinite(markers).all(2)
    visible = (markers[:, :, 0] < 0.5 * markers[:, :1, 0]) & (markers[:, :, 1] > 2 * markers[:, :1, 1]) & present
    eligible = present[:, :1] & present & ~np.logical_or.accumulate(visible, axis=1)
    score = np.where(eligible[:, :-HORIZON], score, np.nan)
    onset = np.where(visible.any(1), visible.argmax(1), markers.shape[1])
    followup = present[:, 1:-1] & present[:, 2:]
    return score, onset, followup


def replay(records, model):
    keys, markers = observed_tracks(records)
    score, onset, followup = score_tracks(markers, keys.dose_nM.to_numpy(), model)
    first = first_alert(score, model["threshold"])
    present = np.isfinite(markers).all(2)
    n = len(keys)
    keys["valid_baseline"] = present[:, 0]
    keys["last_observed_minute"] = np.where(present.any(1), 360 - 30 * present[:, ::-1].argmax(1), np.nan)
    keys["complete_grid"] = present.all(1)
    keys["scored_cutoffs"] = np.isfinite(score).sum(1)
    keys["first_alert_minute"] = np.where(first >= 0, first * 30, np.nan)
    keys["crossing_minute"] = np.where(onset < len(MINUTES), onset * 30, np.nan)
    keys["outcome"] = outcomes(first, onset, followup)
    keys.loc[~keys.valid_baseline, "outcome"] = "no_baseline"
    keys["intervening_gap"] = (keys.outcome == "60_min") & ~present[np.arange(n), first + 1]
    lo, hi = model["training_dose_range_nM"]
    keys["dose_outside_training_range"] = ~keys.dose_nM.between(lo, hi)
    i, f = np.where(np.isfinite(score))
    windows = keys.iloc[i][KEY].reset_index(drop=True).assign(minute=30 * f, score=score[i, f])
    return keys, windows


def summarize(group):
    s = group[group.valid_baseline]
    events = s.crossing_minute.notna().sum()
    n30 = (s.outcome == "30_min").sum()
    n60 = (s.outcome == "60_min").sum()
    false = (s.outcome == "false").sum()
    unknown = (s.outcome == "unverifiable").sum()
    return dict(
        input_tracks=len(group),
        baselined=len(s),
        full_grid=int(s.complete_grid.sum()),
        measured_at_6h=int((s.last_observed_minute == 360).sum()),
        measured_crossings=int(events),
        warned_30=int(n30),
        warned_60=int(n60),
        false=int(false),
        unverifiable=int(unknown),
        sensitivity=(n30 + n60) / events if events else np.nan,
        false_per_100=100 * false / len(s) if len(s) else np.nan,
        conservative_per_100=100 * (false + unknown) / len(s) if len(s) else np.nan,
    )
