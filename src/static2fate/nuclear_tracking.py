"""Track Vicar Hoechst detections chronologically, independently of reference masks and outcomes."""

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

from .fields import link_tracks, segment_nuclei_classical

LENGTH_SCALE = 0.325 * 1.59
NATIVE_MINUTES = 3


def segment_frame(image):
    return segment_nuclei_classical(
        image[None],
        sigma=2 * LENGTH_SCALE,
        min_area=round(80 * LENGTH_SCALE**2),
        min_distance=round(9 * LENGTH_SCALE),
    )[0]


def detect_prefix(blue):
    if blue.ndim != 3 or not 1 <= len(blue) <= 41 or not np.isfinite(blue).all():
        raise ValueError("expected one to 41 finite single-channel Hoechst images")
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
        frames.append(table.assign(minute=frame * NATIVE_MINUTES))
    return pd.concat(frames, ignore_index=True)


def track_observations(detections, cadence):
    """Return reached baseline nuclei on the common half-hour model grid; track is the opening nucleus label."""
    if cadence not in (3, 30):
        raise ValueError("expected 3 or 30 minutes")
    data = detections[detections.minute.mod(cadence).eq(0)].sort_values(["minute", "label"]).copy()
    if data.empty or not data.minute.eq(0).any():
        return data.assign(track=pd.Series(dtype=int)).iloc[:0]
    data["frame"] = data.minute // cadence
    linked = link_tracks(data, search_range=70 * LENGTH_SCALE * np.sqrt(cadence / 30), memory=2)
    first = linked.loc[linked.minute.eq(0), ["particle", "label"]].rename(columns={"label": "track"})
    landmarks = linked[linked.minute.mod(30).eq(0)]
    return landmarks.merge(first, on="particle", how="inner", validate="many_to_one").drop(
        columns=["particle", "frame"]
    )
