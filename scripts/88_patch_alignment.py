"""Issue fixed, local-matching and distance-weighted forecasts from half-hour Hoechst images."""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.measure import regionprops

from static2fate.nuclear_tracking import LENGTH_SCALE, segment_frame
from static2fate.patch_alignment import METHODS, OFFSETS, align_step, windows
from static2fate.plate_validation import KEY
from static2fate.timing import load_timing_model, score_timing_tracks, write_scores

replay = importlib.import_module("77_online_nuclear")
WORK = replay.WORK.parent / "patch_alignment"


def opening_points(mask):
    labels, points = [], []
    for region in regionprops(mask):
        points_in_region = region.coords
        center = np.asarray(region.centroid)
        idx = ((points_in_region - center) ** 2).sum(axis=1).argmin()
        labels.append(region.label)
        points.append(points_in_region[idx])
    return np.asarray(labels, dtype=int), np.asarray(points, dtype=int).reshape(-1, 2)


def issue(images, plate, well, field):
    if images.ndim != 3 or len(images) != 5 or not np.isfinite(images).all():
        raise ValueError("expected five finite grayscale frames at 30-minute intervals")
    masks = [segment_frame(im) for im in images]
    tracks, start = opening_points(masks[0])
    counts = [np.bincount(m.ravel()) for m in masks]
    sums = [np.bincount(m.ravel(), weights=im.ravel()) for m, im in zip(masks, images, strict=True)]
    patches = [windows(im) for im in images]
    all_scores, geometry = [], {}
    models = {"opening": load_timing_model(replay.OPENING), "updated": load_timing_model(replay.NUCLEAR)}
    for method in METHODS:
        centers = start
        origins, centers_at, weights_at, observations = [], [], [], []
        for i, mask in enumerate(masks):
            if i:
                origins.append(centers)
                centers, w = align_step(patches[i - 1], patches[i], centers, method)
                weights_at.append(w)
                centers_at.append(centers)
            label = mask[centers[:, 0], centers[:, 1]]
            seen = label > 0
            active = label[seen]
            observations.append(
                pd.DataFrame(
                    dict(
                        plate=plate,
                        well=well,
                        field=field,
                        track=tracks[seen],
                        minute=30 * i,
                        area=counts[i][active] / LENGTH_SCALE**2,
                        hoechst_nuc_mean=sums[i][active] / counts[i][active],
                        label=active,
                    )
                )
            )
        records = pd.concat(observations, ignore_index=True)
        scores = records.loc[records.minute.eq(0), KEY]
        for name, head in models.items():
            forecasts = (
                score_timing_tracks(records, head)[KEY + ["score"]].rename(columns={"score": name})
                if len(records)
                else scores[KEY].assign(**{name: np.nan})
            )
            scores = scores.merge(forecasts, on=KEY, how="left", validate="one_to_one")
        current = records[records.minute.eq(120)][KEY + ["label"]].rename(columns={"label": "label_2h"})
        scores = scores.merge(current, on=KEY, how="left", validate="one_to_one")
        all_scores.append(scores.assign(method=method, fallback=scores.updated.fillna(scores.opening)))
        geometry[method + "_origins"] = np.stack(origins)
        geometry[method + "_centers"] = np.stack(centers_at)
        # One-hot methods compress well. Keep the exact soft weights used in the point readout.
        geometry[method + "_weights"] = np.stack(weights_at)
    return pd.concat(all_scores, ignore_index=True), dict(geometry, track=tracks, offsets=OFFSETS)


def condition_run(condition):
    directory = WORK / condition
    directory.mkdir(exist_ok=True, parents=True)
    rows = []
    for line in replay.download.source.LINES:
        for i in range(1, 8):
            field = f"{line}_{condition}_{i}"
            with np.load(replay.download.RAW / (field + ".npz")) as raw:
                np.testing.assert_array_equal(raw["frames"][::10], replay.download.REFERENCE_FRAMES)
                scored, geometry = issue(raw["blue"][::10], "Vicar-" + line, condition, field)
            np.savez_compressed(directory / (field + ".npz"), **geometry)
            rows.append(scored)
    pd.concat(rows, ignore_index=True).to_parquet(directory / "issued.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ["do", "bp"]:
        sub.add_parser(name)
    movie = sub.add_parser("movie", help="five half-hour grayscale Hoechst images at 1.59 pixels/µm")
    movie.add_argument("input", type=Path)
    movie.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "movie":
        if args.out.exists():
            raise FileExistsError(args.out)
        images = replay.read_movie_prefix(args.input, 30, 30)
        frame, _ = issue(images, "external", "unspecified", args.input.stem)
        write_scores(frame, args.out)
    else:
        condition_run(args.action)
