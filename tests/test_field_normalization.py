import importlib
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy.special import expit

from static2fate.field_normalization import FIELD_MODELS, clipped_logits, preserve_opening_mean
from static2fate.nuclear_tracking import with_hoechst_percentile
from static2fate.timing import field_nuclear_features, load_timing_model

ROOT = Path(__file__).resolve().parents[1]


def test_percentiles_use_every_detection_at_its_own_time_and_field():
    df = pd.DataFrame(
        dict(
            plate="p",
            well="w",
            field=["a"] * 5 + ["b"],
            minute=[0, 0, 30, 30, 30, 0],
            label=[1, 2, 1, 2, 3, 1],
            hoechst_nuc_mean=[4.0, 4.0, 4.0, 4.0, 10.0, 1.0],
        )
    )
    got = with_hoechst_percentile(df)
    np.testing.assert_allclose(got.hoechst_field_percentile, [0.5, 0.5, 1 / 3, 1 / 3, 5 / 6, 0.5])
    shifted = df.assign(hoechst_nuc_mean=df.hoechst_nuc_mean**2 * (df.minute + 1) + 52)
    np.testing.assert_array_equal(
        with_hoechst_percentile(shifted).hoechst_field_percentile, got.hoechst_field_percentile
    )
    for invalid in [
        pd.concat([df, df.iloc[:1]]),
        df.assign(minute=np.nan),
        df.assign(hoechst_nuc_mean=np.inf),
    ]:
        with pytest.raises(ValueError):
            with_hoechst_percentile(invalid)


def test_normalized_features_ignore_future_and_use_past_for_gaps():
    x = np.array([[[3.0, 0.2], [np.nan, np.nan], [7.0, 0.8], [100.0, 2.0]]])
    out = field_nuclear_features(x, 2)
    np.testing.assert_allclose(out, [[np.log(8), 0.8, np.log(2), 0.6, np.log(2), 0.6]])
    with pytest.raises(ValueError):
        field_nuclear_features(x, 3)
    for name, path in FIELD_MODELS.items():
        model = load_timing_model(path)
        assert model["minutes"] == ([0] if name == "field_opening" else [120])


def test_reconcile_uses_every_reached_nucleus_and_preserves_groups():
    data = pd.DataFrame(
        dict(
            plate="p",
            well=["a"] * 4 + ["b"] * 3 + ["c"],
            field="f",
            track=[1, 2, 3, 4, 1, 2, 3, 1],
            opening=[0.1, 0.4, 0.7, 0.98, 1.0, 1.0, 0.4, 0.0],
            field_update=[0.0, 0.5, 1.0, np.nan, 0.5, 0.9, np.nan, 0.3],
        )
    )
    got = preserve_opening_mean(data)
    np.testing.assert_allclose(got.mean_preserved_update[:3].mean(), 0.4, atol=1e-12)
    assert got.mean_preserved_update[:3].is_monotonic_increasing
    np.testing.assert_allclose(got.opening_field_mean.iloc[:3], 0.4)
    np.testing.assert_array_equal(got.mean_preserved_update.iloc[[4, 5, 7]], [1, 1, 0])
    assert got.iloc[[3, 6]].mean_preserved_update.isna().all()
    np.testing.assert_array_equal(got.iloc[[3, 6]].mean_preserved_fallback, [0.98, 0.4])
    assert preserve_opening_mean(data.assign(field_update=np.nan)).mean_preserved_fallback.equals(
        data.opening
    )
    assert preserve_opening_mean(data.assign(outcome=1)).mean_preserved_update.equals(
        got.mean_preserved_update
    )
    for bad in [
        data.assign(field_update=-0.1),
        data.assign(opening=np.nan),
        pd.concat([data, data.iloc[:1]]),
    ]:
        with pytest.raises(ValueError):
            preserve_opening_mean(bad)


def test_local_offset_only_uses_calibration_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = importlib.import_module("84_field_normalization_audit")
    df = pd.DataFrame(
        dict(line=["A", "A", "A", "B"], field=["A_1", "A_2", "A_3", "B_3"], by_12h=[1, 1, 0, 0], prior=0.3)
    )
    for method in audit.HEADS:
        df[method] = [0.1, 0.4, 0.5, 0.8]
    held, _ = audit.local_predictions(df, (1, 2))
    assert held.field.tolist() == ["A_3", "B_3"]
    np.testing.assert_allclose(held.local_prior, [2.5 / 3, 0.3])
    prior, shift = audit.fit_offset(df.opening[:2], df.by_12h[:2])
    np.testing.assert_allclose(expit(clipped_logits(df.opening[:2]) + shift).mean(), prior)
    assert held.cal_opening.iloc[-1] == 0.8
    changed = df.copy()
    changed.loc[2:, "by_12h"] = 1
    alternate, _ = audit.local_predictions(changed, (1, 2))
    pd.testing.assert_frame_equal(held.drop(columns="by_12h"), alternate.drop(columns="by_12h"))


def test_raw_tiff_optional_outputs_and_fallback(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    replay = importlib.import_module("77_online_nuclear")
    y, x = np.ogrid[:64, :64]
    frame = (220 * ((x - 18) ** 2 + (y - 18) ** 2 < 40) + 350 * ((x - 44) ** 2 + (y - 44) ** 2 < 40)).astype(
        np.uint16
    )
    movie = np.stack([frame.copy() for _ in range(5)])
    movie[-1, 35:, 35:] = 0
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, movie, photometric="minisblack")
    args = Namespace(
        input=path, out=tmp_path / "default.csv", interval=30, cadence=30, plate="p", well="w", field="f"
    )
    replay.score_movie(args)
    default = pd.read_csv(args.out)
    args.field_normalized, args.out = True, tmp_path / "research.csv"
    replay.score_movie(args)
    research = pd.read_csv(args.out)
    pd.testing.assert_frame_equal(default, research[default.columns])
    assert research.field_opening.notna().all() and research.field_update.notna().sum() == 1
    np.testing.assert_allclose(research.mean_preserved_fallback, research.opening)
    assert research.field_update_model_sha256.str.len().eq(64).all()
    with pytest.raises(FileExistsError):
        replay.score_movie(args)
