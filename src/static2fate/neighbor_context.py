"""Measure local nuclear context at an observed frame in a single tracked microscope field."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RADIUS = 64.0  # native S-BIAD2515 pixels
OWN = ["own_step_log", "own_previous"]
LOCAL = ["count_log", "nearest_scaled", "area_log", "hoechst_log", "green_red", "linked_fraction"]
MOTION = ["relative_step_log", "closing"]
MARKERS = ["area", "hoechst_nuc_mean", "cl488a_ring_mean", "cl561_ring_mean"]
INPUTS = ["particle", "frame", "y", "x", *MARKERS]


def local_context(table, frame=5):
    """Use all current detections as peers. Return one row for each current nucleus."""
    subset = table.loc[table.frame.isin([frame - 1, frame])]
    if subset[["frame", "particle"]].isna().any().any() or subset.duplicated(["frame", "particle"]).any():
        raise ValueError("expected unique particle identities at each time in a single field")
    if not np.isfinite(subset[["y", "x"]].to_numpy(dtype=float)).all():
        raise ValueError("expected finite centroid coordinates")
    now = subset[subset.frame.eq(frame)].set_index("particle").sort_index()
    past = subset[subset.frame.eq(frame - 1)].set_index("particle").reindex(now.index)
    xy = now[["y", "x"]].to_numpy(dtype=float)
    before = past[["y", "x"]].to_numpy(dtype=float)
    velocity = xy - before
    step = np.linalg.norm(velocity, axis=1)
    result = pd.DataFrame(np.nan, index=now.index, columns=OWN + LOCAL + MOTION)
    result["own_step_log"] = np.log1p(step)
    result["own_previous"] = np.isfinite(step).astype(float)
    result["count_log"] = 0.0
    signals = now[MARKERS].to_numpy(dtype=float)
    if np.isinf(signals).any() or (signals < 0).any():
        raise ValueError("expected nonnegative raw measurements or missing values")
    pairs = cKDTree(xy).query_pairs(RADIUS, output_type="ndarray")
    if not len(pairs):
        return result.reset_index()

    a, b = np.concatenate([pairs, pairs[:, ::-1]]).T
    # Relative movement removes common translation of both nuclei and the stage.
    dist = np.linalg.norm(xy[a] - xy[b], axis=1)
    prior_dist = np.linalg.norm(before[a] - before[b], axis=1)
    rel_step = np.linalg.norm(velocity[a] - velocity[b], axis=1)
    area, hoechst, green, red = np.log1p(signals[b]).T
    neighbors = pd.DataFrame(
        dict(
            particle=now.index.to_numpy()[a],
            dist=dist,
            area_log=area,
            hoechst_log=hoechst,
            green_red=green - red,
            linked=np.isfinite(rel_step),
            relative_step_log=np.log1p(rel_step),
            closing=prior_dist - dist,
        )
    )
    groups = neighbors.groupby("particle")
    result.loc[groups.size().index, "count_log"] = np.log1p(groups.size())
    result["nearest_scaled"] = groups.dist.min() / RADIUS
    result["linked_fraction"] = groups.linked.mean().where(result.own_previous.eq(1))
    cols = ["area_log", "hoechst_log", "green_red", *MOTION]
    result[cols] = groups[cols].median()
    return result.reset_index()
