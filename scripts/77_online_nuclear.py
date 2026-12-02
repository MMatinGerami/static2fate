"""Fit the opening-image comparator or issue frozen forecasts from unlabelled two-hour Hoechst movies."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from static2fate.field_normalization import FIELD_MODELS, preserve_opening_mean
from static2fate.forecast import OUT
from static2fate.plate_validation import KEY, MARKERS
from static2fate.timing import (
    MODEL,
    load_timing_model,
    pack_head,
    score_timing_tracks,
    write_scores,
)

download = importlib.import_module("76_vicar_two_hours")
study = importlib.import_module("68_timing_updates")
NUCLEAR = MODEL.with_name("vicar_nuclear_timing_2h_v1.json")
OPENING = MODEL.with_name("vicar_nuclear_opening_v1.json")
CHANGES = MODEL.with_name("vicar_nuclear_changes_v1.json")
REFERENCE = MODEL.with_name("vicar_nuclear_hoechst_reference_v1.json")
NATIVE_MODELS = {"opening": OPENING, "updated": NUCLEAR, "changes": CHANGES}
WORK = OUT / "vicar/online_nuclear"


def fit_comparators():
    from static2fate.forecast import linear_model

    source = OUT / "vicar/from_0h"
    records = pd.read_parquet(source / "tracks_overlap60.parquet")
    truth = pd.read_parquet(source / "first_alerts.parquet").query('overlap == .6 and model == "relative"')
    cohort, base, history = importlib.import_module("66_vicar_death_timing").landmark(records, truth)
    for path, schema, t, x in [
        (OPENING, "static2fate.nuclear_opening.v1", 0, base),
        (CHANGES, "static2fate.nuclear_changes.v1", 120, history[:, len(MARKERS) :]),
    ]:
        fitted = linear_model(x[cohort.known], cohort.loc[cohort.known, "by_12h"])
        model = dict(load_timing_model(NUCLEAR), schema=schema, minutes=[t], heads=[pack_head(fitted)])
        scored = score_timing_tracks(records, model)
        expected = cohort[KEY].assign(expected=fitted.predict_proba(x)[:, 1])
        observed = records.loc[records.minute.eq(t), KEY].merge(expected, on=KEY, validate="one_to_one")
        check = scored.merge(observed, on=KEY, how="outer", validate="one_to_one")
        np.testing.assert_allclose(check.score, check.expected, rtol=1e-7, atol=1e-7, equal_nan=False)
        study.freeze(model, path)
        print(f"{path.name}: fitted on {cohort.known.sum()} cases and checked {len(check)} scores.")
    training = cohort.loc[cohort.known, KEY].merge(
        records.loc[records.minute.eq(120), KEY + ["hoechst_nuc_mean"]], on=KEY, validate="one_to_one"
    )
    if len(training) != cohort.known.sum():
        raise ValueError("missing a two-hour training measurement")
    low, high = training.hoechst_nuc_mean.quantile([0.01, 0.99])
    study.freeze(
        dict(
            schema="static2fate.native_hoechst_reference.v1",
            minute=120,
            measurement="hoechst_nuc_mean",
            training_cells=len(training),
            p01=low,
            p99=high,
            model_sha256=hashlib.sha256(NUCLEAR.read_bytes()).hexdigest(),
        ),
        REFERENCE,
    )


def describe_intensity(pred, tracks):
    payload = REFERENCE.read_bytes()
    ref = json.loads(payload)
    if (
        ref["schema"] != "static2fate.native_hoechst_reference.v1"
        or ref["measurement"] != "hoechst_nuc_mean"
        or ref["minute"] != 120
        or ref["model_sha256"] != hashlib.sha256(NUCLEAR.read_bytes()).hexdigest()
        or not 0 <= ref["p01"] < ref["p99"] < np.inf
    ):
        raise ValueError("unexpected two-hour fluorescence reference")
    current = tracks.loc[tracks.minute.eq(120), KEY + ["hoechst_nuc_mean"]].rename(
        columns={"hoechst_nuc_mean": "hoechst_2h"}
    )
    out = pred.merge(current, on=KEY, how="left", validate="one_to_one")
    valid = out.hoechst_2h.notna()
    if not valid.equals(out.updated.notna()):
        raise ValueError("expected a measurement for every issued update")
    out["hoechst_outside_reference"] = (
        (~out.hoechst_2h.between(ref["p01"], ref["p99"])).astype("boolean").where(valid)
    )
    return out.assign(
        hoechst_training_p01=ref["p01"],
        hoechst_training_p99=ref["p99"],
        hoechst_reference_sha256=hashlib.sha256(payload).hexdigest(),
    )


def score_field(detections, cadence, plate, well, field, models):
    from static2fate.nuclear_tracking import track_observations

    tracks = track_observations(detections, cadence).assign(plate=plate, well=well, field=field)
    base = tracks.loc[tracks.minute.eq(0), KEY].copy()
    for col, model in models.items():
        if tracks.empty:
            base[col] = pd.Series(dtype=float)
        else:
            scored = score_timing_tracks(tracks, model)[KEY + ["score"]].rename(columns={"score": col})
            base = base.merge(scored, on=KEY, how="left", validate="one_to_one")
            base[col] = base[col].astype(float)
    return base.assign(cadence=cadence, fallback=base.updated.fillna(base.opening)), tracks[
        KEY + ["minute", "label", *MARKERS]
    ].assign(cadence=cadence)


def frozen_models():
    return {col: load_timing_model(path) for col, path in NATIVE_MODELS.items()}


def score(condition):
    from static2fate.nuclear_tracking import detect_prefix

    models = frozen_models()
    issued, observations = [], []
    for line in download.source.LINES:
        for i in range(1, 8):
            field = f"{line}_{condition}_{i}"
            with np.load(download.RAW / (field + ".npz")) as raw:
                np.testing.assert_array_equal(raw["frames"], download.FRAMES)
                detections = detect_prefix(raw["blue"])
            for cadence in [30, 3]:
                pred, tracks = score_field(detections, cadence, "Vicar-" + line, condition, field, models)
                issued.append(pred)
                observations.append(tracks)
            print(field, flush=True)
    path = WORK / condition
    path.mkdir(exist_ok=True, parents=True)
    pd.concat(issued, ignore_index=True).to_parquet(path / "issued.parquet", index=False)
    pd.concat(observations, ignore_index=True).to_parquet(path / "tracks.parquet", index=False)


def verify_prefixes():
    from static2fate.nuclear_tracking import detect_prefix, track_observations

    checked = 0
    for condition in ["do", "bp"]:
        full = pd.read_parquet(WORK / condition / "tracks.parquet")
        for field, group in full.groupby("field"):
            with np.load(download.RAW / (field + ".npz")) as raw:
                short = detect_prefix(raw["blue"][:31])
            for cutoff in [60, 90]:
                for cadence in [3, 30]:
                    previous = track_observations(short[short.minute.le(cutoff)], cadence)
                    original = group[group.cadence.eq(cadence) & group.minute.le(cutoff)]
                    cols = ["minute", "label", "track", *MARKERS]
                    order = ["minute", "label"]
                    pd.testing.assert_frame_equal(
                        previous[cols].sort_values(order, ignore_index=True),
                        original[cols].sort_values(order, ignore_index=True),
                    )
                    checked += 1
    print(f"{checked} truncated replays reproduced earlier track assignments and measurements.")


def read_movie_prefix(path, interval, cadence):
    import tifffile

    if cadence < interval:
        raise ValueError("tracking cadence must be at least the acquisition interval")
    with tifffile.TiffFile(path) as tif:
        if len(tif.series) != 1 or tif.series[0].axes not in {"TYX", "IYX", "QYX"}:
            raise ValueError("expected one grayscale time series without channel or z axes")
        pages = range(0, 120 // interval + 1, cadence // interval)
        if len(tif.pages) <= pages[-1] or any(len(tif.pages[i].shape) != 2 for i in pages):
            raise ValueError("expected two hours of grayscale, single-field, single-plane TIFF pages")
        return np.stack([tif.pages[i].asarray(maxworkers=1) for i in pages])


def score_movie(args):
    from static2fate.nuclear_tracking import detect_prefix, with_hoechst_percentile

    if args.out.exists():
        raise FileExistsError(args.out)
    if args.out.suffix.lower() not in {".csv", ".parquet"}:
        raise ValueError("choose a .csv or .parquet output")
    blue = read_movie_prefix(args.input, args.interval, args.cadence)
    detections = detect_prefix(blue, interval=args.cadence)
    paths = NATIVE_MODELS.copy()
    normalized = getattr(args, "field_normalized", False)
    if normalized:
        detections = with_hoechst_percentile(detections)
        paths.update(FIELD_MODELS)
    models = {name: load_timing_model(path) for name, path in paths.items()}
    pred, tracks = score_field(
        detections, args.cadence, args.plate, args.well, args.field or args.input.stem, models
    )
    pred = describe_intensity(pred, tracks)
    if normalized:
        pred = preserve_opening_mean(pred)
    for name, path in paths.items():
        pred[name + "_model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_scores(pred, args.out)
    print(f"{len(pred)} opening forecasts; {pred.updated.notna().sum()} updates at two hours.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ["fit", "do", "bp", "verify-prefixes"]:
        sub.add_parser(name)
    movie = sub.add_parser(
        "movie", help="score one native Hoechst TIFF at the Vicar calibration of 1.59 pixels/µm"
    )
    movie.add_argument("input", type=Path)
    movie.add_argument("--out", type=Path, required=True)
    movie.add_argument("--interval", type=int, choices=[3, 30], required=True, help="minutes between TIFF pages")
    movie.add_argument("--cadence", type=int, choices=[3, 30], default=30)
    movie.add_argument("--plate", default="external")
    movie.add_argument("--well", default="unspecified")
    movie.add_argument("--field")
    movie.add_argument(
        "--field-normalized", action="store_true",
        help="include exploratory field-relative forecasts and the opening-mean control",
    )
    args = parser.parse_args()
    if args.action == "fit":
        fit_comparators()
    elif args.action == "movie":
        score_movie(args)
    elif args.action == "verify-prefixes":
        verify_prefixes()
    else:
        score(args.action)
