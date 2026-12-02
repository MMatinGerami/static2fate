"""Explore field-matched training and retaining the rank from each observation."""

import argparse
import importlib
import json

import numpy as np
import pandas as pd

from static2fate.forecast import fit_field_ranker, history_features
from static2fate.plate_validation import KEY, MINUTES
from static2fate.timing import (
    MODEL,
    load_timing_model,
    pack_head,
    running_field_ranks,
    score_timing_tracks,
)

study = importlib.import_module("68_timing_updates")
audit = importlib.import_module("69_timing_replay")
RANK_MODEL = MODEL.with_name("vicar_shape_rank_v1.json")


def fit_rank_updates():
    records, truth, panel = study.load_study()
    pred = pd.read_parquet(study.WORK / "held_line_predictions.parquet")
    visible = np.isfinite(panel).all(axis=2)
    visible &= visible[:, :1].copy()
    y = truth.death_minute.le(720).to_numpy()
    line = truth.line.to_numpy()
    fields = truth.field.to_numpy()
    rows, heads, pooled = [], [], []
    for f, t in enumerate(MINUTES):
        seen = visible[:, f]
        known = seen & study.known_after(truth, t)
        frame = truth[KEY].assign(minute=t)
        for method, measurements in [("shape", panel[:, :, 2:]), ("combined", panel)]:
            x = history_features(measurements, f)
            score = np.full(len(truth), np.nan)
            for held in np.unique(line):
                train = known & (line != held)
                test = seen & (line == held)
                ranker = fit_field_ranker(x[train], y[train], fields[train])
                if test.any():
                    score[test] = ranker.decision_function(x[test])
            frame[method + "_paired"] = score
            if method == "shape":
                ranker = fit_field_ranker(x[known], y[known], fields[known])
                heads.append(pack_head(ranker))
                pooled.append(truth.loc[seen, KEY].assign(minute=t, expected=ranker.decision_function(x[seen])))
        rows.append(frame)
    model = dict(
        load_timing_model(),
        schema="static2fate.shape_rank.v1",
        heads=heads,
        score_interpretation="Within-field ranking for earlier documented death",
    )
    portable = score_timing_tracks(records, model).merge(
        pd.concat(pooled), on=KEY + ["minute"], how="outer", validate="one_to_one"
    )
    np.testing.assert_allclose(portable.score, portable.expected, rtol=1e-12, atol=1e-12, equal_nan=False)
    payload = json.dumps(model, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if RANK_MODEL.exists() and RANK_MODEL.read_text() != payload:
        raise ValueError("existing frozen rank model differs")
    if not RANK_MODEL.exists():
        with RANK_MODEL.open("x") as f:
            f.write(payload)
    return pred.merge(pd.concat(rows), on=KEY + ["minute"], validate="one_to_one")


def compare(pred, condition):
    feature_sets = ["shape", "combined"] if condition == "st" else ["shape"]
    effects, metrics = [], []
    for features in feature_sets:
        ordinary, paired = features, features + "_paired"
        for col in [ordinary, paired]:
            ranks = running_field_ranks(pred, col)[KEY + ["minute", "running_rank"]]
            pred = pred.merge(
                ranks.rename(columns={"running_rank": col + "_memory"}),
                on=KEY + ["minute"],
                how="left",
                validate="one_to_one",
            )
        at_six = pred[pred.minute.eq(360) & pred.known & pred.visible]
        for col in [ordinary, ordinary + "_memory", paired, paired + "_memory"]:
            metrics.append(audit.field_metrics(at_six, col).assign(method=col))
        for a, b, name in [
            (paired, ordinary, "pair_training"),
            (ordinary + "_memory", ordinary, "memory_ordinary"),
            (paired + "_memory", paired, "memory_pairwise"),
            (paired + "_memory", ordinary, "pair_and_memory"),
        ]:
            effects.extend(
                dict(feature_set=features, **r)
                for r in audit.paired_effects(at_six, a, b, name, 360, metrics=["auroc", "concordance", "ap"])
            )
        sub = audit.attach_score(at_six, pred[pred.minute.eq(120)], paired + "_memory")
        effects.extend(
            dict(feature_set=features, **r)
            for r in audit.paired_effects(
                sub,
                paired + "_memory",
                "retained",
                "pair_memory_6h_vs_2h",
                360,
                metrics=["auroc", "concordance", "ap"],
            )
        )
    fields = pd.concat(metrics, ignore_index=True)
    by_line = fields.groupby(["line", "method"], as_index=False).agg(
        cells=("cells", "sum"),
        early=("early", "sum"),
        mixed_fields=("auroc", "count"),
        auroc=("auroc", "mean"),
        concordance=("concordance", "mean"),
        ap=("ap", "mean"),
    )
    pred.to_parquet(study.WORK / (condition + "_rank_updates.parquet"), index=False)
    pd.DataFrame(effects).to_csv(audit.TABLE / f"timing_{condition}_rank_effects.csv", index=False)
    by_line.to_csv(audit.TABLE / f"timing_{condition}_ranks.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["st", "do"])
    condition = parser.parse_args().condition
    if condition == "st":
        pred = fit_rank_updates()
    else:
        pred = pd.read_parquet(study.WORK / "held_treatment_predictions.parquet")
        raw = pd.read_parquet(study.OUT / "vicar" / "shape_do" / "observations.parquet")
        scores = score_timing_tracks(raw, load_timing_model(RANK_MODEL))
        pred = pred.merge(
            scores.rename(columns={"score": "shape_paired"}),
            on=KEY + ["minute"],
            how="left",
            validate="one_to_one",
        )
    compare(pred, condition)


if __name__ == "__main__":
    main()
