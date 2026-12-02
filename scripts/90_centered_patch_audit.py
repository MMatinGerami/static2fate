"""Measure residual patch correspondence on causal, tracker-centered fields of view."""

import importlib

import numpy as np
import pandas as pd
from skimage.measure import regionprops

from static2fate.patch_alignment import align_step, same_cell_fraction, windows

audit = importlib.import_module("89_patch_alignment_audit")
study = audit.study
GRID = np.stack(np.meshgrid([-16, 0, 16], [-16, 0, 16], indexing="ij"), axis=-1).reshape(-1, 2)


def grid_positions(previous, current, shape):
    a = previous[:, None, :] + GRID
    b = current[:, None, :] + GRID
    ok = ((a >= 0) & (a < shape) & (b >= 0) & (b < shape)).all(axis=2)
    cell, offset = np.nonzero(ok)
    return cell, (GRID[offset] == 0).all(axis=1), a[ok], b[ok]


def original_identity(mask, centers):
    patches = windows(mask, reference=True)[centers[:, 0], centers[:, 1]]
    ids = np.zeros(len(centers), dtype=int)
    support = np.zeros(len(centers))
    for i, patch in enumerate(patches):
        count = np.bincount(patch.ravel())
        label = count.argmax()
        if label and count[label] >= 0.6 * patch.size:
            ids[i] = label
            support[i] = count[label] / patch.size
    return ids, support


def centroid_table(images):
    rows = []
    for i, im in enumerate(images):
        for r in regionprops(study.segment_frame(im)):
            y, x = np.rint(r.centroid).astype(int)
            rows.append((30 * i, r.label, y, x))
    return pd.DataFrame(rows, columns=["minute", "label", "y", "x"])


def score_pair(images, times, linked):
    prev, now = times
    a = linked[linked.minute.eq(prev)]
    b = linked[linked.minute.eq(now)]
    common = a.merge(b, on="track", validate="one_to_one", suffixes=("_a", "_b"))
    cell, center, origin, search = grid_positions(
        common[["y_a", "x_a"]].to_numpy(dtype=int),
        common[["y_b", "x_b"]].to_numpy(dtype=int),
        images[0].shape,
    )
    weights = {}
    before, after = windows(images[prev // 30]), windows(images[now // 30])
    for method in ["fixed", "hard", "soft"]:
        _, weights[method] = align_step(before, after, origin, method, search_centers=search)
    return common.track.to_numpy()[cell], center, origin, search, weights


def field_rows(images, masks, linked, anchors):
    centers = centroid_table(images)
    ids = np.sort(linked.loc[linked.minute.eq(0), "track"].unique())
    sample = np.random.default_rng(42).choice(ids, min(24, len(ids)), replace=False)
    subset = linked[linked.track.isin(sample)].merge(
        centers, on=["minute", "label"], how="left", validate="one_to_one"
    )
    if subset[["y", "x"]].isna().any().any():
        raise ValueError("a recorded centroid could not be reproduced")
    out = []
    for t in range(1, 5):
        tracks, central, source_pos, search, weights = score_pair(images, (30 * (t - 1), 30 * t), subset)
        # Issue every query above; use reference identities only to judge the returned weights.
        ref, support = original_identity(masks[t - 1], source_pos)
        present = (ref > 0) & np.isin(ref, np.unique(masks[t]))
        focal = anchors.reindex(tracks).to_numpy()
        zones = {
            "center": central,
            "peripheral_focal": ~central & np.isfinite(focal) & (ref == focal),
            "peripheral_other": ~central & np.isfinite(focal) & (ref != focal),
        }
        fractions = {
            name: same_cell_fraction(masks[t], ref[present], search[present], w[present])
            for name, w in weights.items()
        }
        for name, zone in zones.items():
            kept = zone[present]
            if kept.any():
                out.append(
                    dict(
                        zone=name,
                        minute=30 * t,
                        queries=kept.sum(),
                        original=support[present][kept].sum(),
                        **{k: v[kept].sum() for k, v in fractions.items()},
                    )
                )
    return out, len(sample)


def main():
    all_rows = []
    for condition in ["do", "bp"]:
        directory = study.replay.WORK / condition
        tracks = pd.read_parquet(directory / "tracks.parquet").query("cadence==30")
        audited = pd.read_parquet(
            directory / ("audited_phase.parquet" if condition == "bp" else "audited.parquet")
        ).query("cadence==30")
        for (line, field), g in audited.groupby(["line", "field"]):
            frames = study.replay.download.REFERENCE_FRAMES
            with (
                np.load(study.replay.download.RAW / (field + ".npz")) as raw,
                np.load(study.replay.download.reference_file(field, condition)) as data,
            ):
                indices = np.searchsorted(data["frames"], frames)
                np.testing.assert_array_equal(data["frames"][indices], frames)
                np.testing.assert_array_equal(raw["frames"][frames], frames)
                rows, n = field_rows(
                    raw["blue"][frames],
                    data["mask"][indices],
                    tracks[tracks.field.eq(field)],
                    g.set_index("track").source,
                )
            all_rows.extend(
                dict(**r, condition=condition, line=line, field=field, sampled_opening=n) for r in rows
            )
    sites = pd.DataFrame(all_rows)
    sites = sites.groupby(["condition", "line", "field", "zone"], as_index=False).agg(
        queries=("queries", "sum"),
        sampled_opening=("sampled_opening", "first"),
        **{m: (m, "sum") for m in ["original", "fixed", "hard", "soft"]},
    )
    for col in ["original", "fixed", "hard", "soft"]:
        sites[col] /= sites.queries
    sites.to_csv(audit.TABLE / "patch_centered_fields.csv", index=False)
    summary = []
    for (condition, zone), g in sites.groupby(["condition", "zone"]):
        s = g.set_index(["line", "field"])
        for method in ["fixed", "hard", "soft"]:
            delta, low, high = audit.field_effect(s[method] - s.fixed)
            scores = s.groupby(level="line")[[method, "original"]].mean().mean()
            summary.append(
                dict(
                    condition=condition,
                    zone=zone,
                    method=method,
                    queries=g.queries.sum(),
                    fields=len(g),
                    lines=g.line.nunique(),
                    original=scores["original"],
                    fraction=scores[method],
                    delta_vs_centered=delta,
                    ci_low=low,
                    ci_high=high,
                )
            )
    pd.DataFrame(summary).to_csv(audit.TABLE / "patch_centered_summary.csv", index=False)


if __name__ == "__main__":
    main()
