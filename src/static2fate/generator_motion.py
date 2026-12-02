"""Estimate local motion in the generator's cell-centered, observed Hoechst crops."""

import numpy as np

from .patch_alignment import align_step, windows

CROP = 128
STRIDE = 8
CENTRAL = slice(32, 96)


def displacement_at(previous, latest, points):
    """Match current native-pixel centers backward and return bounded forward displacement in grid units."""
    prior, _ = align_step(windows(latest), windows(previous), points, "hard")
    return np.clip((points - prior) / STRIDE, -1, 1).astype(np.float32)


def peripheral_motion(previous, latest):
    """Forward (dy, dx) on the 16 × 16 adapter grid, in units of one feature-map site."""
    if previous.shape != (CROP, CROP) or latest.shape != previous.shape:
        raise ValueError("expected two 128 × 128 Hoechst images")
    if not np.isfinite(previous).all() or not np.isfinite(latest).all():
        raise ValueError("expected finite observed intensities")
    axis = np.arange(STRIDE // 2, CROP, STRIDE)
    centers = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    outside = ~((centers >= CENTRAL.start) & (centers < CENTRAL.stop)).all(axis=1)
    points = centers[outside]
    # The forecast is anchored on the last observation, so locate each current patch in the previous one.
    flow = np.zeros_like(centers, dtype=np.float32)
    flow[outside] = displacement_at(previous, latest, points)
    return flow.reshape(len(axis), len(axis), 2).transpose(2, 0, 1).copy()


def neighbor_velocity(centers, velocities, *, stride=STRIDE):
    """Assign the closest peripheral neighbor's (dy,dx) to each site and taper it over 8–24 pixels.

    Centers are in native crop coordinates and velocities in native pixels per half-hour.
    Input order resolves exact spatial ties. Return native-pixel velocities and the shared taper.
    """
    centers, velocities = np.asarray(centers), np.asarray(velocities)
    if centers.ndim != 2 or centers.shape[1] != 2 or velocities.shape != centers.shape or not len(centers):
        raise ValueError("one two-dimensional velocity required per neighbor")
    if stride not in (1, STRIDE) or not np.isfinite(centers).all() or not np.isfinite(velocities).all():
        raise ValueError("invalid neighbor coordinates, velocities or grid")
    axis = np.arange(stride // 2, CROP, stride)
    coords = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    # Stream across neighbors to keep memory independent of the number in a crowded field.
    nearest = np.full(coords.shape[:2], np.inf)
    values = np.zeros_like(coords, dtype=np.float32)
    for center, velocity in zip(centers, velocities, strict=True):
        squared = np.square(coords - center).sum(axis=2)
        closer = squared < nearest
        values[closer] = velocity
        nearest[closer] = squared[closer]
    weight = np.clip((24 - np.sqrt(nearest)) / 16, 0, 1).astype(np.float32)
    weight[((coords >= CENTRAL.start) & (coords < CENTRAL.stop)).all(axis=2)] = 0
    return (np.clip(values, -STRIDE, STRIDE) * weight[:, :, None]).transpose(2, 0, 1).copy(), weight


def move_latest(image, centers, velocities):
    """Warp a measured image for one half-hour using bounded neighbor velocities."""
    from scipy.ndimage import map_coordinates

    shift, _ = neighbor_velocity(centers, velocities, stride=1)
    coords = np.indices((CROP, CROP), dtype=np.float32) - shift
    return np.stack([map_coordinates(ch.astype(np.float32), coords, order=1, mode="nearest") for ch in image])
