"""Refit the research timing models at each observed landmark and freeze the shape-only candidate."""

import json

import numpy as np
import pandas as pd

from static2fate.forecast import OUT, history_features, linear_model
from static2fate.plate_validation import KEY, MARKERS, MINUTES
from static2fate.timing import MODEL, SHAPE, measurement_panel, pack_head, score_timing_tracks

WORK = OUT / "vicar" / "updates"
METHODS = ["nuclear", "shape", "combined", "latest"]


def load_study():
    shapes = OUT / "vicar" / "shape_st"
    nuclear = pd.read_parquet(OUT / "vicar/from_0h/tracks_overlap60.parquet")
    records = nuclear.merge(
        pd.read_parquet(shapes / "observations.parquet"), on=KEY + ["minute"], how="left", validate="one_to_one"
    )
    keys, panel = measurement_panel(records, MARKERS + SHAPE)
    truth = keys.merge(pd.read_parquet(shapes / "annotations.parquet"), on=KEY, how="left", validate="one_to_one")
    if truth.line.isna().any():
        raise ValueError("unmatched study identity")
    return records, truth, panel


def known_after(truth, t):
    return (truth.death_type.isin([1, 2]) & truth.death_minute.gt(t)).to_numpy()


def held_predictions(truth, panel):
    seen = np.isfinite(panel).all(axis=2)
    seen &= seen[:, :1].copy()
    y = truth.death_minute.le(720).to_numpy()
    lines = truth.line.to_numpy()
    results, heads, pooled = [], [], []
    for f, t in enumerate(MINUTES):
        seen_now = seen[:, f]
        known = known_after(truth, t)
        trainable = seen_now & known
        design = dict(
            nuclear=history_features(panel[:, :, :2].astype(np.float32), f),
            shape=history_features(panel[:, :, 2:], f),
            combined=history_features(panel, f),
            latest=history_features(panel, f, history=False),
        )
        frame = truth.assign(minute=t, visible=seen_now, known=known, by_12h=y)
        for method, x in design.items():
            score = np.full(len(truth), np.nan)
            for line in np.unique(lines):
                train = trainable & (lines != line)
                test = seen_now & (lines == line)
                if test.any():
                    score[test] = linear_model(x[train], y[train]).predict_proba(x[test])[:, 1]
            frame[method] = score
        # Both sides of the primary comparison can also be fitted on an identical six-hour training set.
        if t == 360:
            common = trainable & seen[:, 4]
            for label, cutoff in [("matched_train_2h", 4), ("matched_train_6h", f)]:
                x = history_features(panel, cutoff)
                frame[label] = np.nan
                for line in np.unique(lines):
                    train = common & (lines != line)
                    test = seen_now & seen[:, 4] & (lines == line)
                    frame.loc[test, label] = linear_model(x[train], y[train]).predict_proba(x[test])[:, 1]
        x = design["shape"]
        clf = linear_model(x[trainable], y[trainable])
        heads.append(pack_head(clf))
        pooled.append(truth.loc[seen_now, KEY].assign(minute=t, score=clf.predict_proba(x[seen_now])[:, 1]))
        results.append(frame)
    return pd.concat(results, ignore_index=True), heads, pd.concat(pooled, ignore_index=True)


def freeze(model, path):
    payload = json.dumps(model, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError(f"existing frozen artifact differs: {path.name}")
    if not path.exists():
        with path.open("x") as f:
            f.write(payload)


def main():
    records, truth, panel = load_study()
    pred, heads, reference = held_predictions(truth, panel)
    model = dict(
        schema="static2fate.shape_timing.v1",
        source="10.5281/zenodo.2601562",
        training_condition="staurosporine, 500 nM",
        population="source-tracked cells with a verified subsequent death",
        endpoint_minute=720,
        minutes=MINUTES.tolist(),
        measurements=SHAPE,
        heads=heads,
    )
    scored = score_timing_tracks(records, model)
    compared = reference.merge(
        scored, on=KEY + ["minute"], suffixes=("_fit", "_portable"), validate="one_to_one", how="outer"
    )
    np.testing.assert_allclose(
        compared.score_fit, compared.score_portable, atol=1e-12, rtol=1e-12, equal_nan=False
    )
    freeze(model, MODEL)
    # Export the earlier two-hour research reference refitted on all eligible staurosporine lines.
    # Its held-line performance is evaluated above, before fitting this all-line model.
    frame = pred.loc[pred.minute.eq(120)].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[KEY], truth[KEY])
    train = frame.visible & frame.known
    x = history_features(panel[:, :, :2].astype(np.float32), 4)
    fitted = linear_model(x[train], frame.loc[train, "by_12h"])
    nuclear = dict(
        model,
        schema="static2fate.nuclear_timing.v1",
        measurements=MARKERS,
        minutes=[120],
        heads=[pack_head(fitted)],
        fluorescence_source="10.5281/zenodo.4531900",
    )
    portable = score_timing_tracks(records, nuclear)
    expected = truth.loc[frame.visible, KEY].assign(expected=fitted.predict_proba(x[frame.visible])[:, 1])
    check = expected.merge(portable, on=KEY, how="outer", validate="one_to_one")
    np.testing.assert_allclose(check.expected, check.score, rtol=1e-12, atol=1e-12, equal_nan=False)
    freeze(nuclear, MODEL.with_name("vicar_nuclear_timing_2h_v1.json"))
    WORK.mkdir(exist_ok=True, parents=True)
    pred.to_parquet(WORK / "held_line_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
