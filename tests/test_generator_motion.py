import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from static2fate.generator_motion import peripheral_motion
from static2fate.neighborhood import NeighborAttention, adjacent_distance
from static2fate.video import VideoUNet, sample_video

ROOT = Path(__file__).resolve().parents[1]


def test_backward_matching_reports_forward_peripheral_motion():
    rng = np.random.default_rng(42)
    texture = rng.integers(30, 220, size=(17, 17), dtype=np.uint8)
    prev = np.zeros((128, 128), np.uint8)
    now = prev.copy()
    prev[8:25, 8:25] = texture
    now[12:29, 16:33] = texture
    flow = peripheral_motion(prev, now)
    np.testing.assert_array_equal(flow[:, 2, 3], [0.5, 1.0])
    np.testing.assert_array_equal(flow[:, 4:12, 4:12], 0)
    np.testing.assert_array_equal(peripheral_motion(now, now), 0)
    with pytest.raises(ValueError):
        peripheral_motion(now[:32], now)


def test_gaussian_shift_has_correct_direction_and_original_zero_path():
    off = torch.arange(-1, 2)
    motion = torch.zeros(2, 2, 4, 4)
    motion[0, 1, 1, 1] = 1.0
    motion[1, 0, 2, 2] = -0.5
    distance = adjacent_distance(off, motion)[:, 0]
    assert distance[0, :9, 1, 1].argmin() == 3 and distance[0, 9:, 1, 1].argmin() == 5
    torch.testing.assert_close(distance[1, :9, 2, 2].reshape(3, 3)[:, 1], torch.tensor([2.25, 0.25, 0.25]))
    default = adjacent_distance(off)
    torch.testing.assert_close(
        adjacent_distance(off, torch.zeros_like(motion)), default.expand(2, 1, 18, 4, 4).float()
    )
    layer = NeighborAttention(4, 1, width=2)
    torch.nn.init.normal_(layer.out.weight)
    x = torch.randn(6, 4, 4, 4)
    torch.testing.assert_close(layer(x, 3), layer(x, 3, torch.zeros_like(motion)), rtol=0, atol=0)
    assert not torch.equal(layer(x, 3), layer(x, 3, motion))


def test_sampler_motion_applies_to_both_guidance_branches_and_frozen_weights():
    torch.manual_seed(4)
    model = VideoUNet(ch=8, cdim=32, n_fates=3, in_ch=4, neighbor_radius=1).eval()
    torch.nn.init.normal_(model.neighbor.out.weight, std=0.2)
    ctx = torch.randn(2, 4, 8, 8)
    cf = torch.tensor([2, 4])
    fate = torch.tensor([0, 2])
    frames = torch.tensor([[6, 7], [6, 7]])
    x = torch.randn(2, 2, 4, 8, 8)
    flow = torch.rand(2, 2, 4, 4) * 2 - 1
    base = sample_video(model, frames, fate, ctx, cf, steps=1, x0=x, clamp=False)
    zero = sample_video(model, frames, fate, ctx, cf, steps=1, x0=x, clamp=False, neighbor_motion=flow * 0)
    torch.testing.assert_close(base, zero, rtol=0, atol=0)
    result = sample_video(model, frames, fate, ctx, cf, steps=1, x0=x, clamp=False, neighbor_motion=flow)
    from static2fate.flow import null_fate

    with torch.no_grad():
        s = torch.zeros(2)
        vc = model(x, s, frames, fate, ctx, cf, neighbor_motion=flow)
        vu = model(x, s, frames, torch.full_like(fate, null_fate(model)), ctx, cf, neighbor_motion=flow)
    torch.testing.assert_close(result, x + vu + 2 * (vc - vu), atol=2e-5, rtol=2e-5)
    assert not torch.allclose(base, result)
    for bad in [flow[:1], flow * 0 + float("nan"), flow * 0 + 2]:
        with pytest.raises(ValueError):
            sample_video(model, frames, fate, ctx, cf, steps=1, neighbor_motion=bad)


def test_neighbor_diagnostic_excludes_unavailable_targets_and_field_padding(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = importlib.import_module("93_generator_motion_audit")
    # At t=2 h particle 2 is 48 pixels to the right of 1, moving 8 px per half-hour relative to it.
    rows = [
        (1, 4, 100, 98),
        (1, 5, 100, 100),
        (1, 6, 100, 102),
        (2, 4, 100, 138),
        (2, 5, 100, 148),
        (2, 6, 100, 158),
        (3, 5, 155, 100),
        (4, 6, 140, 130),
    ]
    table = pd.DataFrame(rows, columns=["particle", "frame", "y", "x"])
    flow = np.zeros((2, 16, 16))
    flow[1, :, :] = 1
    errors, coverage = audit.motion_diagnostic(table, 1, flow)
    assert coverage[0] == dict(hours=0.5, available=2, reached=1, previous_and_reached=1)
    assert coverage[1]["reached"] == 0 and coverage[2]["reached"] == 0
    e = pd.DataFrame(errors).query("cohort=='previous_and_reached'").set_index("method")
    assert e.loc["motion", "distance"] == e.loc["tracked", "distance"] == 0
    assert e.loc["fixed", "distance"] == 8 and e.loc["reversed", "distance"] == 16
    outside, center = audit.support([0, 0], [1900, 1900])
    assert not np.any(outside & center) and (outside | center).sum() == 64**2 and center.sum() == 32**2
    idx = pd.MultiIndex.from_product([list("ABCD"), [1, 2, 3]], names=["well", "field"])
    p = audit.paired_fields(pd.Series(1.0, index=idx), pd.Series(0.0, index=idx), primary=True)
    assert p["delta"] == p["ci_low"] == p["ci_high"] == 1 and p["p"] == 2 / 4096


def test_sparse_neighbor_matches_and_causal_pair_selection(monkeypatch):
    from static2fate.generator_motion import STRIDE, displacement_at

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    region = importlib.import_module("94_peripheral_motion_transfer")
    raw = np.random.default_rng(42).integers(0, 255, (192, 192), dtype=np.uint8)
    pad = np.pad(raw, 64)
    moved = np.pad(np.roll(raw, 4, axis=1), 64)
    table = pd.DataFrame(
        [
            (1, 1, 80, 80),
            (1, 4, 80, 80),
            (1, 5, 80, 80),
            (2, 4, 82, 125),
            (2, 5, 82, 129),
            (3, 1, 2, 2),
            (3, 4, 2, 2),
            (3, 5, 2, 2),
            (1, 6, 80, 90),
            (2, 6, 82, 140),
        ],
        columns=["particle", "frame", "y", "x"],
    )
    issued, n = region.field_forecasts(table, pad, moved)
    assert n == 2 and len(issued) == 1 and issued.focal.item() == 1 and issued.neighbor.item() == 2
    sparse = displacement_at(pad[80:208, 80:208], moved[80:208, 80:208], np.array([[68, 116]]))
    dense = peripheral_motion(pad[80:208, 80:208], moved[80:208, 80:208])
    np.testing.assert_array_equal(sparse[0], dense[:, 8, 14])
    np.testing.assert_array_equal(issued[["dy", "dx"]].to_numpy(), sparse * STRIDE)
    alt = table.copy()
    alt.loc[alt.frame > 5, ["y", "x"]] = 5000
    pd.testing.assert_frame_equal(issued, region.field_forecasts(alt, pad, moved)[0])
    rows, cov = region.judge(issued, table, n)
    assert len(rows) == 8 and cov[1]["reached"] == 1 and cov[2]["reached"] == 0


def test_tracked_guidance_and_direct_warp_use_signed_peripheral_motion(monkeypatch):
    from static2fate.generator_motion import move_latest, neighbor_velocity

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = importlib.import_module("96_tracked_generator_audit")
    pts = np.array([[20, 20], [60, 60]])
    vel = np.array([[0, 15], [8, 8]])
    flow, taper = neighbor_velocity(pts, vel)
    assert flow[1, 2, 2] == 8 and taper[2, 2] == 1
    assert taper[7, 7] == 0 and taper[-1, -1] == 0
    image = np.zeros((3, 128, 128))
    image[:, 20, 20] = 220
    shifted = move_latest(image, pts, vel)
    assert shifted[0, 20, 28] == 220 and shifted[0, 20, 20] == 0
    assert audit.neighbor_mask(pts).sum() == 17**2
    np.testing.assert_array_equal(shifted[:, 32:96, 32:96], image[:, 32:96, 32:96])
