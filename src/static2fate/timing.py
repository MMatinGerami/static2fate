"""Measure whole-cell shape and score observed nuclear, shape and reporter histories on a 30-minute grid."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from skimage.measure import regionprops_table

from .forecast import ROOT, history_features, transformed_history
from .plate_validation import KEY, MARKERS, MINUTES

SHAPE = ["cell_area_um2", "eccentricity", "solidity", "circularity"]
GREEN = ["caspase_mean", "caspase_p90"]
FIELD_MARKERS = ["area", "hoechst_field_percentile"]
MODEL = ROOT / "models/vicar_shape_timing_v1.json"
FEATURE_SLICES = {
    "static2fate.nuclear_opening.v1": slice(0, len(MARKERS)),
    "static2fate.field_nuclear_opening.v1": slice(0, len(FIELD_MARKERS)),
    "static2fate.nuclear_changes.v1": slice(len(MARKERS), None),
}


def cell_shapes(labels, pixels_per_um=1.59):
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any():
        raise ValueError("expected a 2D image of nonnegative integer cell IDs")
    if not np.isfinite(pixels_per_um) or pixels_per_um <= 0:
        raise ValueError("pixels_per_um must be positive and finite")
    p = regionprops_table(labels, properties=("label", "area", "eccentricity", "solidity", "perimeter_crofton"))
    return pd.DataFrame(
        dict(
            track=p["label"],
            cell_area_um2=p["area"] / pixels_per_um**2,
            eccentricity=p["eccentricity"],
            solidity=p["solidity"],
            circularity=4 * np.pi * p["area"] / p["perimeter_crofton"] ** 2,
        )
    )


def measurement_panel(records, columns):
    required = KEY + ["minute", *columns]
    if set(required) - set(records):
        raise ValueError(f"missing columns: {sorted(set(required) - set(records))}")
    df = records[required]
    if df.empty or df[KEY].isna().any().any() or not df.minute.isin(MINUTES).all():
        raise ValueError("each observation needs track keys and a time on the 0–360 min grid")
    if df.duplicated(KEY + ["minute"]).any():
        raise ValueError("duplicate observation at one track and time")
    values = df[columns].to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("measurements must be finite and nonnegative or missing")
    keys = df[KEY].drop_duplicates().sort_values(KEY, ignore_index=True)
    index = pd.MultiIndex.from_frame(keys)
    stacked = df.set_index(KEY + ["minute"])
    panel = np.stack(
        [
            stacked[c].unstack("minute").reindex(index=index, columns=MINUTES).to_numpy(dtype=float)
            for c in columns
        ],
        axis=2,
    )
    return keys, panel


def pack_head(fitted):
    imp, scale, reg = fitted.named_steps.values()
    return dict(
        impute=imp.statistics_.tolist(),
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=reg.coef_[0].tolist(),
        intercept=np.asarray(reg.intercept_).item(),
    )


def load_timing_model(path=MODEL):
    model = json.loads(Path(path).read_text())
    contracts = {
        "static2fate.field_nuclear_opening.v1": (FIELD_MARKERS, [0]),
        "static2fate.field_nuclear_timing.v1": (FIELD_MARKERS, [120]),
        "static2fate.nuclear_opening.v1": (MARKERS, [0]),
        "static2fate.nuclear_changes.v1": (MARKERS, [120]),
        "static2fate.nuclear_timing.v1": (MARKERS, [120]),
        "static2fate.shape_timing.v1": (SHAPE, MINUTES.tolist()),
        "static2fate.shape_rank.v1": (SHAPE, MINUTES.tolist()),
        "static2fate.shape_caspase_timing.v1": (SHAPE + GREEN, [120, 360]),
    }
    contract = contracts.get(model["schema"])
    if (
        contract != (model["measurements"], model["minutes"])
        or model["endpoint_minute"] != 720
        or len(model["heads"]) != len(model["minutes"])
    ):
        raise ValueError("unrecognized timing contract")
    columns = FEATURE_SLICES.get(model["schema"], slice(None))
    width = len(range(3 * len(model["measurements"]))[columns])
    for head in model["heads"]:
        for name in ["impute", "mean", "scale", "coef"]:
            v = np.asarray(head[name], float)
            if v.shape != (width,) or not np.isfinite(v).all():
                raise ValueError(f"invalid model field {name}")
        if min(head["scale"]) <= 0 or not np.isfinite(head["intercept"]):
            raise ValueError("invalid model scale or intercept")
    return model


def field_nuclear_features(panel, frame):
    """Log nuclear area and within-image Hoechst percentile, with the original history convention."""
    prefix = panel[:, : frame + 1].copy()
    ranks = prefix[:, :, 1]
    if np.any((ranks <= 0) | (ranks >= 1)):
        raise ValueError("expected midpoint Hoechst percentiles strictly between zero and one")
    prefix[:, :, 0] = np.log1p(prefix[:, :, 0])
    return transformed_history(prefix)


def score_timing_tracks(records, model):
    """Emit scores only at observed cutoffs for cells with observed baselines. No endpoint labels needed."""
    keys, panel = measurement_panel(records, model["measurements"])
    if model["measurements"] == MARKERS:
        # Match the float32 nuclear feature and scaling path used in the original two-hour benchmark.
        panel = panel.astype(np.float32)
    seen = np.isfinite(panel).all(axis=2)
    output = []
    for t, head in zip(model["minutes"], model["heads"], strict=True):
        f = t // 30
        active = seen[:, 0] & seen[:, f]
        if active.any():
            feature_fn = field_nuclear_features if model["measurements"] == FIELD_MARKERS else history_features
            features = feature_fn(panel[active], f)[:, FEATURE_SLICES.get(model["schema"], slice(None))]
            z = np.where(np.isnan(features), np.asarray(head["impute"], dtype=features.dtype), features)
            z -= np.asarray(head["mean"], dtype=z.dtype)
            z /= np.asarray(head["scale"], dtype=z.dtype)
            raw = z @ np.asarray(head["coef"], dtype=z.dtype) + head["intercept"]
            score = raw if model["schema"] == "static2fate.shape_rank.v1" else expit(raw)
            output.append(keys.loc[active].assign(minute=t, score=score))
    if not output:
        return keys.iloc[:0].assign(minute=pd.Series(dtype=int), score=pd.Series(dtype=float))
    return pd.concat(output, ignore_index=True)


def running_field_ranks(data, column="score"):
    """Percentiles within an observed field, with an equal-weight mean over this track's available past."""
    if data.duplicated(KEY + ["minute"]).any():
        raise ValueError("duplicate track and time in rank replay")
    scored = data.loc[data[column].notna(), KEY + ["minute", column]].sort_values(KEY + ["minute"]).copy()
    if not np.isfinite(scored[column]).all():
        raise ValueError("rank replay requires finite scores")
    peers = scored.groupby(KEY[:-1] + ["minute"])[column]
    scored["field_rank"] = (peers.rank(method="average") - 0.5) / peers.transform("size")
    track = scored.groupby(KEY)
    scored["updates"] = track.cumcount() + 1
    scored["running_rank"] = track.field_rank.cumsum() / scored.updates
    return scored


def write_scores(scores, path):
    """Publish a new CSV or Parquet atomically without overwriting existing forecasts."""
    path = Path(path)
    if path.suffix.lower() not in {".csv", ".parquet"}:
        raise ValueError("choose a .csv or .parquet output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        dest = Path(temp) / path.name
        if path.suffix.lower() == ".csv":
            scores.to_csv(dest, index=False)
        else:
            scores.to_parquet(dest, index=False)
        os.link(dest, path)
