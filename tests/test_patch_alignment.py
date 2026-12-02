import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from static2fate.patch_alignment import (
    METHODS,
    OFFSETS,
    ZERO,
    align_step,
    same_cell_fraction,
    windows,
)

ROOT = Path(__file__).resolve().parents[1]


def moving_texture():
    rng = np.random.default_rng(42)
    texture = rng.normal(100, 20, (17, 17))
    a = np.zeros((80, 80))
    b = a.copy()
    a[24:41, 24:41] = texture
    b[28:45, 32:49] = texture * 2 + 30
    return a, b


def test_local_match_preserves_identity_with_motion_and_gain():
    a, b = moving_texture()
    origin = np.array([[32, 32]])
    expected = origin + [[4, 8]]
    mask = np.zeros_like(b, dtype=int)
    mask[28:45, 32:49] = 7
    for method in METHODS:
        got, w = align_step(windows(a), windows(b), origin, method)
        frac = same_cell_fraction(mask, [7], origin, w)
        if method == "hard":
            np.testing.assert_array_equal(got, expected)
            assert frac.item() == 1
        elif method == "soft":
            np.testing.assert_allclose(got, expected, atol=1)
            assert frac.item() > 0.95
        elif method == "fixed":
            np.testing.assert_array_equal(got, origin)
            np.testing.assert_allclose(frac, [13 * 9 / (17 * 17)])
        else:
            assert frac.item() < 1 and w[:, ZERO] < 1
    got, w = align_step(windows(a), windows(b), origin, "hard", search_centers=expected)
    np.testing.assert_array_equal(got, expected)
    assert w[0, ZERO] == 1


def test_flat_border_and_invalid_centers():
    flat = windows(np.ones((40, 40)))
    origin = np.array([[0, 0], [20, 20]])
    dest, p = align_step(flat, flat, origin, "hard")
    np.testing.assert_array_equal(dest, origin)
    np.testing.assert_allclose(
        same_cell_fraction(np.ones((40, 40), int), [1, 1], origin, p), [(9 / 17) ** 2, 1]
    )
    _, w = align_step(flat, flat, origin, "soft")
    np.testing.assert_allclose(w.sum(axis=1), [1, 1])
    assert (w[0, (OFFSETS < 0).any(axis=1)] == 0).all()
    for points in [np.array([3, 5]), np.array([[2.5, 4.0]]), np.array([[40, 0]])]:
        with pytest.raises(ValueError):
            align_step(flat, flat, points, "hard")
    invalid = p.copy()
    invalid[0, :] = 0
    invalid[0, 0] = 1
    with pytest.raises(ValueError):
        same_cell_fraction(np.ones((40, 40), int), [1, 1], origin, invalid)


def test_opening_forecasts_dropout_and_prefix_independence(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    replay = importlib.import_module("88_patch_alignment")
    yy, xx = np.ogrid[:70, :70]
    frame = (
        220 * ((yy - 22) ** 2 + (xx - 22) ** 2 < 45) + 340 * ((yy - 48) ** 2 + (xx - 48) ** 2 < 45)
    ).astype(np.uint16)
    movie = np.repeat(frame[None], 5, axis=0)
    scores, geo = replay.issue(movie, "p", "w", "f")
    dropped = movie.copy()
    dropped[-1] = 0
    scores2, geo2 = replay.issue(dropped, "p", "w", "f")
    assert len(scores) == 8 and scores.updated.notna().all()
    assert scores2.updated.isna().all()
    np.testing.assert_array_equal(scores2.opening, scores2.fallback)
    for method in METHODS:
        np.testing.assert_array_equal(geo[method + "_weights"][:3], geo2[method + "_weights"][:3])
        np.testing.assert_array_equal(geo[method + "_centers"][:3], geo2[method + "_centers"][:3])
    empty, _ = replay.issue(movie * 0, "p", "w", "f")
    assert empty.empty and "updated" in empty


def test_centered_grid_requires_valid_nominal_positions_and_dominant_source(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    centered = importlib.import_module("90_centered_patch_audit")
    cell, focal, a, b = centered.grid_positions(
        np.array([[16, 16]]), np.array([[12, 16]]), np.array([50, 50])
    )
    assert len(cell) == 6 and focal.sum() == 1
    np.testing.assert_array_equal(b - a, np.tile([-4, 0], (6, 1)))
    mask = np.zeros((80, 80), dtype=int)
    mask[10:60, 10:60] = 11
    ids, mass = centered.original_identity(mask, np.array([[30, 30], [10, 10], [70, 70]]))
    np.testing.assert_array_equal(ids, [11, 0, 0])
    np.testing.assert_array_equal(mass, [1.0, 0.0, 0.0])


def test_paired_field_weighting_and_missing_line(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = importlib.import_module("89_patch_alignment_audit")
    delta = pd.Series(
        [1.0, 1.0, 0.0, 0.0],
        index=pd.MultiIndex.from_tuples(
            [("A", "f1"), ("A", "f2"), ("B", "f3"), ("C", "f4")], names=["line", "field"]
        ),
    )
    np.testing.assert_allclose(audit.field_effect(delta), [1 / 3] * 3)
    assert np.isnan(audit.field_effect(delta.iloc[:3])).all()
