import importlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from static2fate.forecast import history_features, risk_set
from static2fate.latent import PrefixContext
from static2fate.neighborhood import NeighborAttention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
policy = importlib.import_module("52_observation_policy")


def test_forecast_uses_only_visible_prefix_and_keeps_censored_windows_out():
    hand = np.ones((3, 6, 4))
    hand[0, 3, 0], hand[0, 3, 3] = 0.4, 2.1
    hand[1, 2, 0] = np.nan
    ok, y = risk_set(hand, 1)
    assert ok.tolist() == [True, False, True]
    assert y.tolist() == [True, False, False]
    assert not risk_set(hand, 3)[0][0]
    observed = history_features(hand, 1)
    hand[:, 2:] = 9999
    np.testing.assert_array_equal(history_features(hand, 1), observed)


def test_prefix_adapter_excludes_unobserved_future_and_has_a_matched_control():
    torch.manual_seed(4)
    h = torch.randn(2, 6, 4, 8, 8)
    cutoff = torch.tensor([2, 4])
    for history in (False, True):
        block = PrefixContext(4, history)
        torch.testing.assert_close(block(h, cutoff), h[[0, 1], cutoff])
        nn.init.normal_(block.mix[-1].weight)
        current = block(h, cutoff)
        contaminated = h.clone()
        contaminated[0, 3:] += 100
        contaminated[1, 5:] -= 100
        torch.testing.assert_close(current, block(contaminated, cutoff))
        h0 = h.clone()
        h0[:, 0] += 10
        assert torch.allclose(current, block(h0, cutoff)) == (not history)


def test_neighbor_attention_reaches_adjacent_positions_without_wrapping_edges():
    h = torch.zeros(2, 1, 5, 5)
    for radius in (0, 1):
        m = NeighborAttention(1, radius, width=1)
        torch.testing.assert_close(m(h, 2), h)
        with torch.no_grad():
            m.qkv.weight.zero_()
            m.qkv.bias.zero_()
            m.qkv.weight[2].fill_(1)
            m.out.weight.fill_(1)
        x = h.clone()
        x[1, 0, 2, 1] = 2
        y = m(x, 2)
        assert bool(y[0, 0, 2, 2] > 0) == bool(radius)
        assert y[0, 0, 2, -1] == 0
        assert torch.isfinite(y).all()


def test_vjepa_pool_and_lora_start_at_reference_and_receive_gradients():
    vj = importlib.import_module("50_vjepa_adapt")
    z = torch.zeros(2, 2, 8, 8, 1)
    z[:, :, 2:6, 2:6] = 1
    tokens = z.reshape(2, -1, 1)
    torch.testing.assert_close(vj.pool(tokens, 8, True), torch.ones(2, 1))
    torch.testing.assert_close(vj.pool(tokens, 8, False), torch.full((2, 1), 0.25))
    linear = nn.Linear(8, 8).requires_grad_(False)
    adapter = vj.LowRank(linear)
    x = torch.randn(2, 8)
    torch.testing.assert_close(adapter(x), linear(x))
    adapter(x).square().sum().backward()
    assert adapter.up.weight.grad.abs().sum() > 0
    assert linear.weight.grad is None


def test_replay_never_uses_unacquired_frames_for_actions():
    fields = [np.array([i]) for i in range(3)]
    p = np.zeros((3, 13))
    vis = np.zeros_like(p, dtype=bool)
    present = np.ones_like(vis)
    onset = np.full(3, 13)

    def run():
        return policy.episode(
            fields, p, vis, present, onset, 1, np.zeros(4), np.random.default_rng(42), "uncertainty"
        )

    _, actions, _, _ = run()
    for f in range(1, 13):
        for g in set(range(3)) - {dict(actions)[f]}:
            p[g, f] = 0.5
            vis[g, f] = True
    assert run()[1] == actions
    assert len(set(actions)) == 12


def test_first_image_scaling_ignores_bright_late_frames(tmp_path, monkeypatch):
    import pandas as pd
    import tifffile

    crops = importlib.import_module("49_observed_crops")
    field = "E-09_F0001"
    labels = pd.DataFrame(
        [dict(track=f"{field}_7", dose_nM=39.06, well_fov=field, apoptotic=False, condensed=False)]
    )
    (tmp_path / "tracks").mkdir()
    labels.to_parquet(tmp_path / "fate_labels.parquet")
    records = [
        dict(track=labels.track[0], frame=t, particle=7, y=32, x=32, **dict.fromkeys(crops.audit.HAND, 1.0))
        for t in range(1, 14)
    ]
    pd.DataFrame(records).to_parquet(tmp_path / "tracks" / f"{field}.parquet")
    first = np.arange(64**2, dtype=np.uint16).reshape(64, 64)
    for c in [1, 2, 4]:
        for t in range(1, 14):
            im = first if t == 1 else np.full_like(first, 2**15)
            tifffile.imwrite(tmp_path / f"{field}_T{t:04d}_Z0001_C{c:02d}.tif", im)
    monkeypatch.setattr(crops, "IMAGES", tmp_path)
    monkeypatch.setattr(crops.base, "P", tmp_path)
    monkeypatch.setattr(crops, "OUT", tmp_path / "observed")
    crops.main()
    pixels = np.load(crops.OUT / "pixels.npy", mmap_mode="r")
    assert pixels[0, 0, 0].max() == 255 and pixels[0, 1, 0, 64, 64] == 255
    assert 120 < pixels[0, 0, 0, 64, 64] < 140
    assert np.load(crops.OUT / "cohort.npz")["track"].tolist() == [f"{field}_7"]


def test_paired_draws_use_the_requested_observation_time(monkeypatch):
    video = importlib.import_module("51_observed_video")
    frames = torch.arange(6, 13)
    noise = torch.randn(2, 7, 4, 8, 8)

    def sampler(model, fr, fate, ctx, cf, steps, x0, clamp):
        torch.testing.assert_close(fr, frames.expand(2, -1))
        torch.testing.assert_close(cf, torch.tensor([4, 4]))
        torch.testing.assert_close(fate, torch.tensor([0, 2]))
        assert ctx.shape == (2, 4, 8, 8) and not clamp
        return x0

    monkeypatch.setattr(video, "sample_video", sampler)
    monkeypatch.setattr(video, "decode", lambda ae, x, std, batch: x)
    result = video.draw_futures(None, None, 1, frames, torch.zeros(1, 4, 8, 8), 4, [0, 2], noise, 2)
    torch.testing.assert_close(result, noise.flatten(0, 1))
