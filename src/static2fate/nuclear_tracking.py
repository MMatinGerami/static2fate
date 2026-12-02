"""Track Vicar Hoechst detections chronologically, independently of reference masks and outcomes."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops_table

from .fields import link_tracks, segment_nuclei_classical

LENGTH_SCALE = 0.325 * 1.59
NATIVE_MINUTES = 3
MAX_MISSES = 2


def with_hoechst_percentile(detections):
    """Rank all detections within each image, before assigning tracks or selecting scored cells."""
    by = [key for key in ["plate", "well", "field"] if key in detections] + ["minute"]
    keys = by + ["label"]
    if (
        detections[keys].isna().any().any()
        or detections.duplicated(keys).any()
        or not np.isfinite(detections.hoechst_nuc_mean).all()
    ):
        raise ValueError("expected unique detections with finite nuclear fluorescence in each image")
    groups = detections.groupby(by, dropna=False).hoechst_nuc_mean
    percentile = (groups.rank(method="average") - 0.5) / groups.transform("size")
    return detections.assign(hoechst_field_percentile=percentile)


def segment_frame(image):
    return segment_nuclei_classical(
        image[None],
        sigma=2 * LENGTH_SCALE,
        min_area=round(80 * LENGTH_SCALE**2),
        min_distance=round(9 * LENGTH_SCALE),
    )[0]


def detect_prefix(blue, interval=NATIVE_MINUTES):
    if (
        interval not in (3, 30)
        or blue.ndim != 3
        or not 1 <= len(blue) <= 120 // interval + 1
        or not np.isfinite(blue).all()
    ):
        raise ValueError(
            "expected a finite single-channel Hoechst prefix through at most two hours, at 3 or 30 minute intervals"
        )
    frames = []
    for frame, image in enumerate(blue):
        labels = segment_frame(image)
        props = regionprops_table(
            labels, intensity_image=image, properties=("label", "centroid", "area", "intensity_mean")
        )
        table = pd.DataFrame(props).rename(
            columns={"centroid-0": "y", "centroid-1": "x", "intensity_mean": "hoechst_nuc_mean"}
        )
        table["area"] /= LENGTH_SCALE**2
        frames.append(table.assign(minute=frame * interval))
    return pd.concat(frames, ignore_index=True)


def assign_candidates(sources, destinations, search_range, *, max_size=None):
    """Solve trackpy's subnet objective at fixed radius, including missed links and newly born particles."""
    src = sorted(sources, key=lambda point: point.uuid)
    dest = sorted(destinations, key=lambda point: point.uuid)
    if not src and not dest:
        return [], []
    if not src or not dest:
        return src or [None] * len(dest), dest or [None] * len(src)
    indices = {point: j for j, point in enumerate(dest)}
    costs = np.full((len(src), len(dest) + len(src)), np.inf)
    for i, point in enumerate(src):
        costs[i, len(dest) + i] = search_range**2
        for target, distance in point.forward_cands:
            # A whole field can have zero detections, so trackpy may skip a timestamp.
            if target.t - point.t <= MAX_MISSES + 1:
                costs[i, indices[target]] = distance**2
    _, assigned = linear_sum_assignment(costs)
    targets = [dest[j] if j < len(dest) else None for j in assigned]
    used = set(targets)
    births = [point for point in dest if point not in used]
    return src + [None] * len(births), targets + births


def track_observations(detections, cadence):
    """Return reached baseline nuclei on the common half-hour model grid; track is the opening nucleus label."""
    if cadence not in (3, 30):
        raise ValueError("expected 3 or 30 minutes")
    data = detections[detections.minute.mod(cadence).eq(0)].sort_values(["minute", "label"]).copy()
    if data.empty or not data.minute.eq(0).any():
        return data.assign(track=pd.Series(dtype=int)).iloc[:0]
    data["frame"] = data.minute // cadence
    linked = link_tracks(
        data,
        search_range=70 * LENGTH_SCALE * np.sqrt(cadence / 30),
        memory=MAX_MISSES,
        link_strategy=assign_candidates,
    )
    first = linked.loc[linked.minute.eq(0), ["particle", "label"]].rename(columns={"label": "track"})
    landmarks = linked[linked.minute.mod(30).eq(0)]
    return landmarks.merge(first, on="particle", how="inner", validate="many_to_one").drop(
        columns=["particle", "frame"]
    )
