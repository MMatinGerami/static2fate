"""Follow a nucleus-centered fluorescence patch using only successive observed frames."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import softmax

HALF = 8
_GRID = np.arange(-16, 17, 4)
OFFSETS = np.stack(np.meshgrid(_GRID, _GRID, indexing="ij"), axis=-1).reshape(-1, 2)
ZERO = int(np.flatnonzero((OFFSETS == 0).all(axis=1)).item())
METHODS = ("fixed", "hard", "soft", "distance")
LOG_PRIOR = -np.square(OFFSETS).sum(axis=1) / (2 * 8**2)


def windows(image, *, reference=False):
    mode = "constant" if reference else "reflect"
    return sliding_window_view(np.pad(image, HALF, mode=mode), (2 * HALF + 1,) * 2)


def candidates(centers, shape):
    coords = centers[:, None, :] + OFFSETS
    valid = ((coords >= 0) & (coords < shape)).all(axis=2)
    return np.clip(coords, 0, np.asarray(shape) - 1), valid


def _normalized(patches):
    x = patches.reshape(*patches.shape[:-2], -1).astype(np.float32)
    x -= x.mean(axis=-1, keepdims=True)
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(lengths > 0, lengths, 1)


def align_step(previous, current, centers, method, *, search_centers=None):
    """Return next integer centers and weights on the candidate patches around each passed center."""
    if method not in METHODS:
        raise ValueError(f"unknown alignment method {method}")
    if previous.ndim != 4 or previous.shape != current.shape or previous.shape[-2:] != (2 * HALF + 1,) * 2:
        raise ValueError("expected matching frame patch grids")
    centers = np.asarray(centers)
    shape = np.array(current.shape[:2])
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.issubdtype(centers.dtype, np.integer):
        raise ValueError("expected integer row/column coordinates")
    if np.any((centers < 0) | (centers >= shape)):
        raise ValueError("center outside image")
    search_centers = centers if search_centers is None else np.asarray(search_centers)
    if search_centers.shape != centers.shape or not np.issubdtype(search_centers.dtype, np.integer):
        raise ValueError("expected one integer search origin per previous patch")
    if np.any((search_centers < 0) | (search_centers >= shape)):
        raise ValueError("search origin outside image")
    weights = np.zeros((len(centers), len(OFFSETS)), dtype=float)
    if method == "fixed":
        weights[:, ZERO] = 1
        return search_centers.copy(), weights
    destination = centers.copy()
    for start in range(0, len(centers), 16):
        section = slice(start, start + 16)
        origin = centers[section]
        coords, valid = candidates(search_centers[section], shape)
        logits = np.where(valid, LOG_PRIOR, -np.inf)
        if method != "distance":
            templates = _normalized(previous[origin[:, 0], origin[:, 1]])
            search = _normalized(current[coords[:, :, 0], coords[:, :, 1]])
            logits = logits + np.einsum("nd,nkd->nk", templates, search) / 0.10
        if method == "hard":
            indices = logits.argmax(axis=1)
            weights[start + np.arange(len(origin)), indices] = 1
        else:
            weights[section] = softmax(logits, axis=1)
        destination[section] = np.rint(np.einsum("nk,nkd->nd", weights[section], coords)).astype(int)
    return destination, weights


def same_cell_fraction(mask, ids, centers, weights):
    """Expected fraction of the spatial support carrying each anchor's reference identity."""
    ids = np.asarray(ids)
    if len(centers) != len(ids) or (ids <= 0).any() or weights.shape != (len(ids), len(OFFSETS)):
        raise ValueError("expected one positive reference ID and candidate distribution per center")
    if (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("invalid patch weights")
    patches = windows(mask, reference=True)
    result = np.empty(len(ids))
    for start in range(0, len(ids), 16):
        section = slice(start, start + 16)
        coords, valid = candidates(centers[section], mask.shape)
        row, col = np.nonzero(weights[section])
        if not valid[row, col].all():
            raise ValueError("positive weight outside field")
        pos = coords[row, col]
        patch = patches[pos[:, 0], pos[:, 1]]
        fraction = (patch == ids[section][row, None, None]).mean(axis=(1, 2))
        result[section] = np.bincount(
            row, weights=weights[section][row, col] * fraction, minlength=len(coords)
        )
    return result
