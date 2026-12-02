"""Fit field-percentile models on staurosporine or issue their forecasts on two held treatments."""

import argparse
import importlib

import numpy as np
import pandas as pd

from static2fate.forecast import OUT, linear_model
from static2fate.nuclear_tracking import detect_prefix, segment_frame, with_hoechst_percentile
from static2fate.plate_validation import KEY, MARKERS
from static2fate.timing import (
    FIELD_MARKERS,
    MODEL,
    field_nuclear_features,
    load_timing_model,
    measurement_panel,
    pack_head,
    score_timing_tracks,
)

replay = importlib.import_module("77_online_nuclear")
source = importlib.import_module("62_vicar_replay")
original = importlib.import_module("66_vicar_death_timing")
WORK = OUT / "vicar/field_normalized"
MODELS = {
    "field_opening": MODEL.with_name("vicar_field_nuclear_opening_v1.json"),
    "field_update": MODEL.with_name("vicar_field_nuclear_2h_v1.json"),
}


def source_records():
    """Compute each image's ranks before matching any nucleus to a published identity."""
    frames = source.SOURCE.FRAMES[:5]
    rows = []
    for line in source.SOURCE.LINES:
        for i in range(1, 8):
            field = f"{line}_st_{i}"
            with np.load(source.SOURCE.RAW / (field + ".npz")) as raw:
                np.testing.assert_array_equal(raw["frames"][:5], frames)
                images, masks = raw["blue"][:5], raw["mask"][:5]
            for t, img, mask in zip(frames, images, masks, strict=True):
                nuclei = segment_frame(img)
                candidates = source.match_nuclei(nuclei, mask, img)
                candidates = candidates.assign(label=np.unique(nuclei[nuclei > 0]), minute=int(t) * 3)
                ranked = with_hoechst_percentile(candidates)
                matched, _ = source.unique_matches(ranked, 0.6)
                rows.append(matched.assign(plate="Vicar-" + line, well="st", field=field))
    return pd.concat(rows, ignore_index=True)


def fit():
    directory = OUT / "vicar/from_0h"
    raw = pd.read_parquet(directory / "tracks_overlap60.parquet").query("minute<=120")
    labels = pd.read_parquet(directory / "first_alerts.parquet").query('overlap==.6 and model=="relative"')
    cohort, _, _ = original.landmark(raw, labels)
    records = raw.merge(
        source_records()[KEY + ["minute", *MARKERS, "hoechst_field_percentile"]],
        on=KEY + ["minute"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_check"),
    )
    for name in MARKERS:
        np.testing.assert_allclose(records[name], records[name + "_check"], atol=1e-10, rtol=0, equal_nan=False)
    keys, panel = measurement_panel(records, FIELD_MARKERS)
    truth = keys.merge(
        cohort[KEY + ["line", "known", "by_12h", "death_minute"]], on=KEY, how="left", validate="one_to_one"
    )
    train = truth.known.to_numpy()
    results = truth[train].copy()
    old = pd.read_parquet(directory / "death_timing.parquet")
    results = results.merge(
        old[KEY + ["baseline", "history"]].rename(columns={"baseline": "opening", "history": "updated"}),
        on=KEY,
        validate="one_to_one",
    )
    for name, path in MODELS.items():
        opening = name == "field_opening"
        minute = 0 if opening else 120
        x = field_nuclear_features(panel, minute // 30)
        if opening:
            x = x[:, :2]
        fitted = linear_model(x[train], truth.by_12h[train])
        model = dict(
            load_timing_model(replay.NUCLEAR),
            schema="static2fate." + ("field_nuclear_opening.v1" if opening else "field_nuclear_timing.v1"),
            measurements=FIELD_MARKERS,
            minutes=[minute],
            heads=[pack_head(fitted)],
            fluorescence_transform="within-image midpoint percentile across all detected nuclei",
        )
        predicted = score_timing_tracks(records, model)
        current = records[records.minute.eq(minute)][KEY]
        expected = keys.assign(expected=fitted.predict_proba(x)[:, 1]).merge(
            current, on=KEY, validate="one_to_one"
        )
        check = expected.merge(predicted, on=KEY, how="outer", validate="one_to_one")
        np.testing.assert_allclose(check.expected, check.score, atol=1e-12, rtol=1e-12, equal_nan=False)
        replay.study.freeze(model, path)
        for line in truth.line.unique():
            held = truth.line.eq(line).to_numpy()
            fold = linear_model(x[train & ~held], truth.by_12h[train & ~held])
            out = truth.loc[train & held, KEY].assign(pred=fold.predict_proba(x[train & held])[:, 1])
            group = results.line.eq(line)
            results.loc[group, name] = (
                results.loc[group, KEY].merge(out, on=KEY, validate="one_to_one").pred.to_numpy()
            )
    WORK.mkdir(exist_ok=True, parents=True)
    results.to_parquet(WORK / "st_held_line.parquet", index=False)
    print(f"Frozen two heads on {train.sum()} staurosporine cases from {results.field.nunique()} fields.")


def target_tracks(condition):
    original_tracks = pd.read_parquet(replay.WORK / condition / "tracks.parquet").query("cadence==30")
    rows = []
    for field, record in original_tracks.groupby("field"):
        with np.load(replay.download.RAW / (field + ".npz")) as raw:
            np.testing.assert_array_equal(raw["frames"][::10], replay.download.REFERENCE_FRAMES)
            detections = with_hoechst_percentile(detect_prefix(raw["blue"][::10], interval=30))
        group = record.merge(
            detections[["minute", "label", *MARKERS, "hoechst_field_percentile"]],
            on=["minute", "label"],
            how="left",
            validate="one_to_one",
            suffixes=("", "_check"),
        )
        for name in MARKERS:
            np.testing.assert_allclose(group[name], group[name + "_check"], atol=1e-10, rtol=0, equal_nan=False)
        rows.append(group[KEY + ["minute", *MARKERS, "hoechst_field_percentile"]])
    return pd.concat(rows, ignore_index=True)


def score(condition):
    tracks = target_tracks(condition)
    issued = pd.read_parquet(replay.WORK / condition / "issued.parquet").query("cadence==30")
    for name, path in MODELS.items():
        out = score_timing_tracks(tracks, load_timing_model(path))[KEY + ["score"]].rename(columns={"score": name})
        issued = issued.merge(out, on=KEY, how="left", validate="one_to_one")
    if issued.field_opening.isna().any() or not issued.field_update.notna().equals(issued.updated.notna()):
        raise ValueError("normalization changed recipient coverage")
    WORK.mkdir(exist_ok=True, parents=True)
    issued.to_parquet(WORK / (condition + "_issued.parquet"), index=False)
    print(condition, len(issued), "opening nuclei,", issued.field_update.notna().sum(), "normalized updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "do", "bp"])
    action = parser.parse_args().action
    if action == "fit":
        fit()
    else:
        score(action)
