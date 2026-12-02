"""Replay a frame-specific affine fluorescence change on nine fields, without biological labels."""

import importlib

import numpy as np
import pandas as pd

from static2fate.field_normalization import FIELD_MODELS
from static2fate.forecast import ROOT
from static2fate.nuclear_tracking import detect_prefix, segment_frame, with_hoechst_percentile
from static2fate.timing import load_timing_model

study = importlib.import_module("83_field_normalization")
GAIN = np.array([2, 1.5, 0.5, 3, 1.25])
OFFSET = np.array([20, 40, 120, 0, 60])


def identical_regions(before, after):
    """Match complete identical pixel regions, independently of watershed label numbering."""
    pairs, count = np.unique(np.stack([before.ravel(), after.ravel()], axis=1), axis=0, return_counts=True)
    total_a, total_b = np.bincount(before.ravel()), np.bincount(after.ravel())
    a, b = pairs.T
    valid = (a > 0) & (b > 0) & (count == total_a[a]) & (count == total_b[b])
    return pd.DataFrame(dict(track=a[valid], shifted_track=b[valid]))


def replay_one(images, condition, line, field, models):
    original = detect_prefix(images, interval=30)
    idx = original.minute.to_numpy() // 30
    altered = images.astype(float) * GAIN[:, None, None] + OFFSET[:, None, None]
    fixed = original.assign(hoechst_nuc_mean=original.hoechst_nuc_mean * GAIN[idx] + OFFSET[idx])
    detected = detect_prefix(altered, interval=30)

    def issue(detections):
        return study.replay.score_field(
            with_hoechst_percentile(detections), 30, "Vicar-" + line, condition, field, models
        )[0]

    base, fixed_scores, pixel_scores = [issue(d) for d in [original, fixed, detected]]
    fixed_delta = base.merge(fixed_scores, on="track", validate="one_to_one", suffixes=("", "_shift"))
    for m in FIELD_MODELS:
        np.testing.assert_array_equal(fixed_delta[m], fixed_delta[m + "_shift"])
    np.testing.assert_array_equal(
        with_hoechst_percentile(original).hoechst_field_percentile,
        with_hoechst_percentile(fixed).hoechst_field_percentile,
    )
    masks = [(segment_frame(a), segment_frame(b)) for a, b in zip(images, altered, strict=True)]
    mapping = identical_regions(*masks[0])
    scored = base.merge(mapping, on="track", validate="one_to_one").merge(
        pixel_scores.rename(columns={"track": "shifted_track"}),
        on="shifted_track",
        validate="one_to_one",
        suffixes=("", "_shift"),
    )
    row = dict(
        condition=condition,
        line=line,
        field=field,
        detections=len(original),
        shifted_detections=len(detected),
        identical_mask_frames=sum(np.array_equal(a, b) for a, b in masks),
        changed_label_pixels=sum(np.count_nonzero(a != b) for a, b in masks),
        opening=len(base),
        shifted_opening=len(pixel_scores),
        identical_opening_regions=len(mapping),
        reached=base.updated.count(),
        shifted_reached=pixel_scores.updated.count(),
        paired_updates=(scored.updated.notna() & scored.updated_shift.notna()).sum(),
    )
    for name in models:
        for replay, df in [("fixed", fixed_delta), ("pixels", scored)]:
            delta = (df[name] - df[name + "_shift"]).abs().dropna()
            row[f"{replay}_{name}_max_abs"] = delta.max()
            row[f"{replay}_{name}_median_abs"] = delta.median()
    return row


def main():
    models = {
        k: load_timing_model(v)
        for k, v in dict(opening=study.replay.OPENING, updated=study.replay.NUCLEAR, **FIELD_MODELS).items()
    }
    rows = []
    for condition in ["st", "do", "bp"]:
        for line in study.source.SOURCE.LINES:
            field = f"{line}_{condition}_1"
            directory = study.source.SOURCE.RAW if condition == "st" else study.replay.download.RAW
            with np.load(directory / (field + ".npz")) as raw:
                images = raw["blue"][:5] if condition == "st" else raw["blue"][::10]
            rows.append(replay_one(images, condition, line, field, models))
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/field_gain_replay.csv", index=False)


if __name__ == "__main__":
    main()
