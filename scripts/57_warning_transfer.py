"""Score baseline nuclei from existing track tables using both locked models."""

import importlib

import numpy as np
import pandas as pd

from static2fate.forecast import DATA, OUT, ROOT
from static2fate.plate_validation import (
    KEY,
    MARKERS,
    MODEL,
    RELATIVE_MODEL,
    load_model,
    observed_tracks,
    replay,
    score_tracks,
    summarize,
)
from static2fate.warnings import first_alert

TABLE = ROOT / "results/tables"


def plate_records(columns=MARKERS, last_frame=13):
    platemap = pd.read_csv(importlib.import_module("02_fate_table").PLATEMAP).set_index("well").dose
    blocks = []
    for file in sorted((DATA.parent / "tracks").glob("*.parquet")):
        df = pd.read_parquet(file, columns=["well_fov", "particle", "frame", *columns])
        baseline = df.loc[df.frame == 1, "particle"]
        df = df.loc[df.frame.between(1, last_frame) & df.particle.isin(baseline)].copy()
        df["plate"] = "S-BIAD2515"
        df["field"] = df.well_fov
        df["well"] = df.field.str.split("_").str[0]
        df["track"] = df.field + "_" + df.particle.astype(str)
        df["minute"] = (df.frame - 1) * 30
        df["dose_nM"] = df.well.map(platemap)
        blocks.append(df[KEY + ["minute", "dose_nM", *columns]])
    return pd.concat(blocks, ignore_index=True)


def membership(keys, training_ids, train_doses):
    dose = keys.dose_nM
    if not set(training_ids).issubset(keys.track):
        raise ValueError("the baseline cohort is missing development tracks")
    return np.select(
        [
            keys.track.isin(training_ids),
            dose.isin(train_doses),
            dose == 0,
            dose < min(train_doses),
            dose > max(train_doses),
        ],
        ["development_fit", "same_wells_new_tracks", "vehicle", "lower_doses", "higher_doses"],
        default="intermediate_doses",
    )


def paired_effects(cells):
    rows = []
    for group, s in cells[~cells.cohort.eq("development_fit")].groupby("cohort"):
        s = s.assign(timely=s.outcome.isin(["30_min", "60_min"]), burden=s.outcome.isin(["false", "unverifiable"]))
        per = s.groupby(["dose_nM", "well", "method"]).agg(
            hits=("timely", "sum"),
            cost=("burden", "sum"),
            events=("crossing_minute", "count"),
            n=("track", "size"),
        )
        p = per.xs("primary", level="method")
        q = per.xs("relative", level="method")
        for metric, num, den, factor in [
            ("sensitivity_difference_pp", "hits", "events", 100),
            ("burden_difference_per100", "cost", "n", 100),
        ]:
            v = pd.DataFrame(dict(diff=q[num] - p[num], den=p[den]))
            rng = np.random.default_rng(42)
            sums = np.zeros((2000, 2))
            for _, g in v.groupby(level="dose_nM"):
                draw = rng.integers(len(g), size=(len(sums), len(g)))
                sums += g.to_numpy()[draw].sum(1)
            ratio = np.divide(
                factor * sums[:, 0], sums[:, 1], out=np.full(len(sums), np.nan), where=sums[:, 1] > 0
            )
            lo, hi = np.nanpercentile(ratio, [2.5, 97.5]) if np.isfinite(ratio).any() else (np.nan, np.nan)
            rows.append(
                dict(
                    cohort=group,
                    comparison="relative minus primary",
                    metric=metric,
                    estimate=factor * v["diff"].sum() / v.den.sum() if v.den.sum() else np.nan,
                    ci_low=lo,
                    ci_high=hi,
                    wells=len(v),
                )
            )
    return pd.DataFrame(rows)


def main():
    records = plate_records()
    with np.load(DATA / "cohort.npz") as dev:
        ids = dev["track"]
        doses = np.unique(dev["dose"])
    keys, markers = observed_tracks(records)
    cohort = membership(keys, ids, doses)
    cells, summary, scale = [], [], []
    for name, file in [("primary", MODEL), ("relative", RELATIVE_MODEL)]:
        model = load_model(file)
        scored, _ = replay(records, model)
        if not scored[KEY].equals(keys[KEY]):
            raise ValueError("track ordering changed")
        scored = scored.assign(cohort=cohort, method=name)
        cells.append(scored)
        for group, g in scored.groupby("cohort"):
            for dose, subset in [("all", g), *g.groupby("dose_nM")]:
                summary.append(
                    dict(
                        method=name,
                        cohort=group,
                        dose_nM=dose,
                        wells=subset.well.nunique(),
                        threshold=model["threshold"],
                        **summarize(subset),
                    )
                )
        original = scored.first_alert_minute.fillna(-30).to_numpy() // 30
        for gain in [0.5, 2.0]:
            unit = markers.copy()
            unit[:, :, 1] *= gain
            scores, onset, _ = score_tracks(unit, keys.dose_nM.to_numpy(), model)
            np.testing.assert_array_equal(np.where(onset == 13, -1, onset * 30), scored.crossing_minute.fillna(-1))
            simulated = first_alert(scores, model["threshold"])
            for c in np.unique(cohort):
                active = cohort == c
                scale.append(
                    dict(
                        method=name,
                        cohort=c,
                        hoechst_multiplier=gain,
                        tracks=active.sum(),
                        first_alert_changed=((simulated != original) & active).sum(),
                        gained=((simulated >= 0) & (original < 0) & active).sum(),
                        lost=((simulated < 0) & (original >= 0) & active).sum(),
                    )
                )
    result = pd.concat(cells, ignore_index=True)
    dest = OUT / "locked_warning"
    dest.mkdir(parents=True, exist_ok=True)
    result.to_parquet(dest / "first_alerts.parquet", index=False)
    pd.DataFrame(summary).to_csv(TABLE / "locked_warning_transfer.csv", index=False)
    paired_effects(result).to_csv(TABLE / "locked_warning_effects.csv", index=False)
    pd.DataFrame(scale).to_csv(TABLE / "locked_warning_gain.csv", index=False)


if __name__ == "__main__":
    main()
