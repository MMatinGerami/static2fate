"""Describe nuclear input shifts after the transfer tests using the frozen model's training reference."""

import importlib

import numpy as np
import pandas as pd
from scipy.special import expit

from static2fate.forecast import OUT, ROOT, history_features
from static2fate.plate_validation import KEY, MARKERS
from static2fate.timing import load_timing_model, measurement_panel

replay = importlib.import_module("77_online_nuclear")
NAMES = [
    "current_area",
    "current_hoechst",
    "area_since_opening",
    "hoechst_since_opening",
    "area_since_previous",
    "hoechst_since_previous",
]


def run():
    source = OUT / "vicar/from_0h"
    raw = pd.read_parquet(source / "tracks_overlap60.parquet")
    labels = pd.read_parquet(source / "first_alerts.parquet").query('overlap==.6 and model=="relative"')
    cohort, _, before = importlib.import_module("66_vicar_death_timing").landmark(raw, labels)
    training = before[cohort.known]
    lower, upper = np.quantile(training, [0.01, 0.99], axis=0)
    head = load_timing_model(replay.NUCLEAR)["heads"][0]
    groups = [("st", "training", training)]
    for condition in ["do", "bp"]:
        work = replay.WORK / condition
        tracks = pd.read_parquet(work / "tracks.parquet").query("cadence==30")
        keys, panel = measurement_panel(tracks, MARKERS)
        inputs = history_features(panel.astype(np.float32), 4)
        scores = pd.read_parquet(work / "issued.parquet").query("cadence==30")
        frame = keys.merge(scores[KEY + ["updated"]], on=KEY, validate="one_to_one", how="left")
        visible = frame.updated.notna().to_numpy()
        if not np.isfinite(inputs[visible]).all():
            raise ValueError("unexpected missing value in an issued nuclear score")
        terms = (inputs[visible] - np.array(head["mean"], np.float32)) / np.array(head["scale"], np.float32)
        logits = terms @ np.array(head["coef"], np.float32) + head["intercept"]
        np.testing.assert_allclose(expit(logits), frame.updated[visible], rtol=1e-6, atol=1e-7)
        for plate in frame.plate.unique():
            groups.append(
                (condition, plate.removeprefix("Vicar-"), inputs[visible & frame.plate.eq(plate).to_numpy()])
            )
    rows = []
    for drug, line, values in groups:
        outside = (values < lower) | (values > upper)
        terms = (values - np.array(head["mean"])) / head["scale"] * head["coef"]
        for j, name in enumerate(NAMES):
            rows.append(
                dict(
                    condition=drug,
                    line=line,
                    cells=len(values),
                    feature=name,
                    median=np.median(values[:, j]),
                    training_p01=lower[j],
                    training_p99=upper[j],
                    outside_fraction=outside[:, j].mean(),
                    any_outside_fraction=outside.any(axis=1).mean(),
                    mean_logit_contribution=terms[:, j].mean(),
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/online_nuclear_input_shift.csv", index=False)


if __name__ == "__main__":
    run()
