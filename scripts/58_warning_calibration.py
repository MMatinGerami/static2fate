"""Exploratory same-dose calibration after transfer. Hold out each well, keep model weights fixed."""

import importlib

import numpy as np
import pandas as pd

from static2fate.forecast import DATA, ROOT
from static2fate.plate_validation import load_model, observed_tracks, score_tracks
from static2fate.warnings import choose_threshold, first_alert, outcomes


def calibrate(scores, onset, followup, locked, budget):
    current = outcomes(first_alert(scores, locked), onset, followup)
    cost = np.isin(current, ["false", "unverifiable"]).sum()
    if cost * 100 <= len(scores) * budget:
        return locked
    return choose_threshold(scores, onset, followup, budget, minimum=locked)


def main():
    source = importlib.import_module("57_warning_transfer")
    records = source.plate_records()
    with np.load(DATA / "cohort.npz") as dev:
        new = records[~records.dose_nM.isin(np.unique(dev["dose"]))]
    keys, markers = observed_tracks(new)
    model = load_model()
    scores, onset, followup = score_tracks(markers, keys.dose_nM.to_numpy(), model)
    locked = model["threshold"]
    rows = []
    for dose in sorted(keys.dose_nM.unique()):
        match = keys.dose_nM.to_numpy() == dose
        wells = keys.loc[match, "well"].unique()
        if len(wells) != 3:
            raise ValueError(f"expected three distinct wells at {dose} nM for two-well calibration")
        for well in wells:
            test = match & (keys.well.to_numpy() == well)
            calibration = match & ~test
            threshold = calibrate(scores[calibration], onset[calibration], followup[calibration], locked, 5)
            for name, cutoff in [("locked", locked), ("two_well_calibration", threshold)]:
                first = first_alert(scores[test], cutoff)
                status = outcomes(first, onset[test], followup[test])
                actual = onset[test] < 13
                false = (status == "false").sum()
                uncertain = (status == "unverifiable").sum()
                hits = np.isin(status, ["30_min", "60_min"]).sum()
                rows.append(
                    dict(
                        dose_nM=dose,
                        held_well=well,
                        policy=name,
                        threshold=cutoff,
                        calibration_wells=",".join(sorted(keys.loc[calibration, "well"].unique())),
                        tracks=test.sum(),
                        measured_crossings=actual.sum(),
                        warned=hits,
                        warned_30=(status == "30_min").sum(),
                        warned_60=(status == "60_min").sum(),
                        false=false,
                        unverifiable=uncertain,
                        conservative_per_100=100 * (false + uncertain) / test.sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/locked_warning_calibration.csv", index=False)


if __name__ == "__main__":
    main()
