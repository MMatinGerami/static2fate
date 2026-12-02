"""Test early information in the green reporter against shape alone at the same landmarks."""

import argparse
import importlib
import json

import numpy as np
import pandas as pd

from static2fate.forecast import OUT, history_features, linear_model
from static2fate.plate_validation import KEY
from static2fate.timing import (
    GREEN,
    MODEL,
    SHAPE,
    load_timing_model,
    measurement_panel,
    pack_head,
    score_timing_tracks,
)

study = importlib.import_module("68_timing_updates")
audit = importlib.import_module("69_timing_replay")
reporter = importlib.import_module("71_vicar_reporter")
CANDIDATE = MODEL.with_name("vicar_caspase_timing_v1.json")


def study_tables(condition):
    directory = OUT / "vicar" / ("shape_" + condition)
    shapes = pd.read_parquet(directory / "observations.parquet")
    records = shapes.merge(
        reporter.read_reporter(condition)[KEY + ["minute", *GREEN]],
        on=KEY + ["minute"],
        validate="one_to_one",
        how="left",
    )
    if records[GREEN].isna().any().any():
        raise ValueError("missing reporter measurements for a published mask")
    if condition == "st":
        matched = pd.read_parquet(OUT / "vicar/from_0h/tracks_overlap60.parquet", columns=KEY + ["minute"])
        records = matched.merge(records, on=KEY + ["minute"], validate="one_to_one", how="left")
    keys, panel = measurement_panel(records, SHAPE + GREEN)
    truth = keys.merge(
        pd.read_parquet(directory / "annotations.parquet"), on=KEY, how="left", validate="one_to_one"
    )
    truth["line"] = truth.plate.str.removeprefix("Vicar-")
    return records, truth, panel


def fit_staurosporine(records, truth, panel):
    seen = np.isfinite(panel).all(axis=2)
    y = truth.death_minute.le(720).to_numpy()
    lines = truth.line.to_numpy()
    heads, rows, pooled = [], [], []
    for t in [120, 360]:
        f = t // 30
        observed = seen[:, 0] & seen[:, f]
        known = study.known_after(truth, t)
        trainable = observed & known
        frame = truth.assign(minute=t, visible=observed, known=known, by_12h=y)
        for method, value in [("shape", panel[:, :, : len(SHAPE)]), ("reporter", panel)]:
            x = history_features(value, f)
            frame[method] = np.nan
            for line in np.unique(lines):
                train = trainable & (lines != line)
                test = observed & (lines == line)
                frame.loc[test, method] = linear_model(x[train], y[train]).predict_proba(x[test])[:, 1]
            if method == "reporter":
                model = linear_model(x[trainable], y[trainable])
                heads.append(pack_head(model))
                pooled.append(
                    truth.loc[observed, KEY].assign(minute=t, expected=model.predict_proba(x[observed])[:, 1])
                )
        rows.append(frame)
    model = dict(
        load_timing_model(),
        schema="static2fate.shape_caspase_timing.v1",
        measurements=SHAPE + GREEN,
        minutes=[120, 360],
        heads=heads,
        fluorescence_source="10.5281/zenodo.4531900",
    )
    portable = score_timing_tracks(records, model).merge(
        pd.concat(pooled), on=KEY + ["minute"], how="outer", validate="one_to_one"
    )
    np.testing.assert_allclose(portable.score, portable.expected, rtol=1e-12, atol=1e-12, equal_nan=False)
    payload = json.dumps(model, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if CANDIDATE.exists() and CANDIDATE.read_text() != payload:
        raise ValueError("existing frozen reporter model differs")
    if not CANDIDATE.exists():
        with CANDIDATE.open("x") as f:
            f.write(payload)
    return pd.concat(rows, ignore_index=True)


def evaluate(pred):
    rows, effects = [], []
    for t, frame in pred.groupby("minute"):
        cases = frame[frame.visible & frame.known & frame.death_minute.ge(t + 120)]
        for subtype, g in [("all", cases), *cases.groupby("death_type")]:
            if g.empty:
                continue
            for method in ["shape", "reporter"]:
                rows.append(audit.field_metrics(g, method).assign(minute=t, death_type=subtype, method=method))
            effects.extend(
                dict(death_type=subtype, **r)
                for r in audit.paired_effects(g, "reporter", "shape", "add_reporter", t)
            )
        if t == 360:
            pair = audit.attach_score(cases, pred[pred.minute.eq(120)], "reporter")
            effects.extend(
                dict(death_type="all", **r)
                for r in audit.paired_effects(pair, "reporter", "retained", "6h_vs_retained_2h", t)
            )
    by = ["minute", "line", "method", "death_type"]
    if not rows:
        return (
            pd.DataFrame(
                columns=by
                + ["cells", "early", "mixed_fields", "auroc", "ap", "concordance", "brier", "mean_score"]
            ),
            pd.DataFrame(
                columns=[
                    "death_type",
                    "comparison",
                    "minute",
                    "line",
                    "metric",
                    "fields",
                    "cells",
                    "estimate",
                    "ci_low",
                    "ci_high",
                ]
            ),
        )
    fields = pd.concat(rows, ignore_index=True)
    fields["brier_sum"] = fields.cells * fields.brier
    fields["score_sum"] = fields.cells * fields.score_mean
    summary = fields.groupby(by, as_index=False).agg(
        cells=("cells", "sum"),
        early=("early", "sum"),
        mixed_fields=("auroc", "count"),
        auroc=("auroc", "mean"),
        ap=("ap", "mean"),
        concordance=("concordance", "mean"),
        brier_sum=("brier_sum", "sum"),
        score_sum=("score_sum", "sum"),
    )
    summary["brier"] = summary.pop("brier_sum") / summary.cells
    summary["mean_score"] = summary.pop("score_sum") / summary.cells
    return summary, pd.DataFrame(effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["st", "do"])
    condition = parser.parse_args().condition
    records, truth, panel = study_tables(condition)
    if condition == "st":
        pred = fit_staurosporine(records, truth, panel)
    else:
        pred = pd.read_parquet(study.WORK / "held_treatment_predictions.parquet")
        pred = pred[pred.minute.isin([120, 360])].copy()
        scores = score_timing_tracks(records, load_timing_model(CANDIDATE)).rename(columns={"score": "reporter"})
        pred = pred.merge(scores, on=KEY + ["minute"], how="left", validate="one_to_one")
        if not np.array_equal(pred.visible, pred.reporter.notna()):
            raise ValueError("shape and reporter risk sets differ")
    summary, effects = evaluate(pred)
    pred.to_parquet(study.WORK / (condition + "_reporter.parquet"), index=False)
    summary.to_csv(audit.TABLE / f"timing_{condition}_reporter.csv", index=False)
    effects.to_csv(audit.TABLE / f"timing_{condition}_reporter_effects.csv", index=False)


if __name__ == "__main__":
    main()
