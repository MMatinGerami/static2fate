"""Fit the opening-image comparator or issue frozen forecasts from unlabelled two-hour Hoechst movies."""

import argparse
import importlib

import numpy as np
import pandas as pd

from static2fate.forecast import OUT
from static2fate.plate_validation import KEY, MARKERS
from static2fate.timing import MODEL, load_timing_model, pack_head, score_timing_tracks

download = importlib.import_module("76_vicar_two_hours")
study = importlib.import_module("68_timing_updates")
NUCLEAR = MODEL.with_name("vicar_nuclear_timing_2h_v1.json")
OPENING = MODEL.with_name("vicar_nuclear_opening_v1.json")
CHANGES = MODEL.with_name("vicar_nuclear_changes_v1.json")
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


def score(condition):
    from static2fate.nuclear_tracking import detect_prefix, track_observations

    opening, nuclear, changes = map(load_timing_model, [OPENING, NUCLEAR, CHANGES])
    issued, observations = [], []
    for line in download.source.LINES:
        for i in range(1, 8):
            field = f"{line}_{condition}_{i}"
            with np.load(download.RAW / (field + ".npz")) as raw:
                np.testing.assert_array_equal(raw["frames"], download.FRAMES)
                detections = detect_prefix(raw["blue"])
            for cadence in [30, 3]:
                tracks = track_observations(detections, cadence).assign(
                    plate="Vicar-" + line, well=condition, field=field
                )
                base = score_timing_tracks(tracks, opening)[KEY + ["score"]].rename(columns={"score": "opening"})
                update = score_timing_tracks(tracks, nuclear)[KEY + ["score"]].rename(columns={"score": "updated"})
                pred = base.merge(update, on=KEY, how="left", validate="one_to_one")
                change = score_timing_tracks(tracks, changes)[KEY + ["score"]].rename(columns={"score": "changes"})
                pred = pred.merge(change, on=KEY, how="left", validate="one_to_one")
                issued.append(pred.assign(cadence=cadence, fallback=pred.updated.fillna(pred.opening)))
                observations.append(tracks[KEY + ["minute", "label", *MARKERS]].assign(cadence=cadence))
            print(field, flush=True)
    path = WORK / condition
    path.mkdir(exist_ok=True, parents=True)
    pd.concat(issued, ignore_index=True).to_parquet(path / "issued.parquet", index=False)
    pd.concat(observations, ignore_index=True).to_parquet(path / "tracks.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "do", "bp"])
    action = parser.parse_args().action
    if action == "fit":
        fit_comparators()
    else:
        score(action)
