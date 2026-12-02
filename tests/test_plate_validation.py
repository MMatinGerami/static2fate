import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from static2fate.plate_validation import (
    KEY,
    MODEL,
    RELATIVE_MODEL,
    load_model,
    observed_tracks,
    replay,
    score_tracks,
    summarize,
)
from static2fate.warnings import feature_panel, two_marker_features

ROOT = Path(__file__).resolve().parents[1]


def observations():
    rows = []
    for track, sequence in [
        ("event", [(0, 100, 40), (60, 49, 81), (90, 100, 40)]),
        ("negative", [(0, 100, 40), (30, 50, 80), (60, 49, 80)]),
        ("lost", [(0, 100, 40)]),
        ("late", [(30, 70, 50)]),
    ]:
        for minute, area, hoechst in sequence:
            rows.append(("p", "C", "f", track, minute, 9.77, area, hoechst))
    return pd.DataFrame(rows, columns=KEY + ["minute", "dose_nM", "area", "hoechst_nuc_mean"])


def test_scoring_across_gaps_and_track_loss():
    model = dict(load_model(), threshold=0)
    cells, windows = replay(observations(), model)
    c = cells.set_index("track")
    assert c.outcome.to_dict() == {
        "event": "60_min",
        "negative": "false",
        "lost": "unverifiable",
        "late": "no_baseline",
    }
    assert c.loc["event", "intervening_gap"]
    assert c.loc["event", "scored_cutoffs"] == 1
    assert c.loc["late", "scored_cutoffs"] == 0
    assert windows.loc[windows.track == "event", "minute"].tolist() == [0]
    summary = summarize(cells)
    assert (summary["baselined"], summary["input_tracks"]) == (3, 4)
    assert summary["conservative_per_100"] == pytest.approx(200 / 3)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("minute", 31, "grid"),
        ("track", None, "needs"),
        ("dose_nM", -1, "nonnegative"),
        ("dose_nM", np.inf, "finite"),
        ("dose_nM", 8.0, "inconsistent"),
        ("area", 0, "positive"),
        ("hoechst_nuc_mean", np.inf, "positive"),
    ],
)
def test_bad_observations(column, value, message):
    data = observations().astype({"hoechst_nuc_mean": float})
    data.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        observed_tracks(data)


def test_plate_field_ids_do_not_collide():
    data = observations()
    plates = pd.concat([data, data.assign(plate="p2"), data.assign(field="f2")])
    assert len(observed_tracks(plates)[0]) == 12
    with pytest.raises(ValueError, match="duplicate"):
        observed_tracks(pd.concat([data, data.iloc[:1]]))


def test_feature_parity_invariance_and_prefix_only():
    rng = np.random.default_rng(42)
    hand = rng.uniform(10, 12, size=(5, 13, 11)).astype("float32")
    hand[0, 2] = np.nan
    dose = np.full(5, 4.88)
    markers = hand[:, :, [0, 3]]
    np.testing.assert_array_equal(two_marker_features(markers, dose), feature_panel(hand, dose)["two_markers"])
    relative = load_model(RELATIVE_MODEL)
    original = score_tracks(markers, dose, relative)[0]
    scaled = markers * np.array([4.0, 0.5], dtype="float32")
    np.testing.assert_allclose(score_tracks(scaled, dose + 99, relative)[0], original, atol=1e-14)
    for model in [load_model(), relative]:
        future = markers.copy()
        future[:, 5:] = [1, 150]
        np.testing.assert_array_equal(
            score_tracks(future, dose, model)[0][:, :5], score_tracks(markers, dose, model)[0][:, :5]
        )


def test_serialized_contract_rejects_mismatched_times(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(dict(load_model(), horizon_minutes=30)))
    with pytest.raises(ValueError, match="time grid"):
        load_model(path)


@pytest.mark.parametrize("ext", ["csv", "parquet"])
def test_scoring_cli_outputs_match_replay(tmp_path, ext):
    data = observations()
    path = tmp_path / ("input." + ext)
    getattr(data, "to_" + ext)(path, index=False)
    out = tmp_path / "results"
    args = [sys.executable, str(ROOT / "scripts/56_validate_warning.py"), str(path), "--out", str(out)]
    subprocess.run(args, check=True, capture_output=True)
    cells, windows = replay(data, load_model(MODEL))
    pd.testing.assert_frame_equal(pd.read_parquet(out / "first_alerts.parquet"), cells, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_parquet(out / "cutoff_scores.parquet"), windows, check_dtype=False)
    summary = pd.read_csv(out / "summary.csv")
    assert summary.input_tracks.tolist() == [len(cells)] * 2
    assert summary.model_sha256.str.len().eq(64).all()
    assert subprocess.run(args, capture_output=True).returncode != 0


def test_endpoint_specific_fit_excludes_held_labels_and_future_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    run = importlib.import_module("59_warning_annexin")
    template = observations().query('track == "negative"')
    records = pd.concat(
        [template.assign(track=str(i), area=template.area + i, other=template.area * (i + 1)) for i in range(8)],
        ignore_index=True,
    )
    records["minute"] *= 2
    keys, marker = observed_tracks(records)
    eligible = run.landmark_scores(keys, marker, load_model())
    train = ["0", "1", "2", "3"]
    labels = pd.DataFrame(dict(track=keys.track, annexin_positive=[True, False] * 4))
    cols = ["area", "hoechst_nuc_mean", "other"]
    expected, n = run.direct_forecasts(eligible, records, cols, train, labels)
    assert n == 4
    labels.loc[~labels.track.isin(train), "annexin_positive"] ^= True
    late = records[records.minute == 120].assign(minute=150, area=0.1, other=1000)
    seen, _ = run.direct_forecasts(eligible, pd.concat([records, late]), cols, train, labels)
    pd.testing.assert_frame_equal(expected, seen)


def test_calibration_keeps_feasible_threshold_and_tightens_only_when_needed(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    calibrate = importlib.import_module("58_warning_calibration").calibrate
    scores = np.array([[0.8], [0.6]])
    onset = np.array([1, 3])
    followup = np.array([[True], [False]])
    assert calibrate(scores, onset, followup, 0.5, 50) == 0.5
    threshold = calibrate(scores, onset, followup, 0.5, 5)
    assert 0.6 < threshold <= 0.8


def test_within_field_ranking_discards_single_class_sites(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    r = importlib.import_module("59_warning_annexin")
    keys = pd.DataFrame(dict(well=["C"] * 6, dose_nM=[4.88] * 6, field=["a"] * 4 + ["b"] * 2, track=range(6)))
    for method in r.METHODS:
        keys[method] = [0.7, 0.5, 0.9, 0.3, 1.0, 1.0]
    labels = pd.DataFrame(dict(track=range(6), annexin_positive=[True, False, True, False, False, False]))
    scored = r.rank_sites(keys, labels, ["well", "dose_nM", "field"]).set_index("field")
    assert scored.loc["a", "annexin_history_auroc"] == 1
    assert np.isnan(scored.loc["b", "annexin_history_auroc"])
    assert scored.loc["b", "measured"] == 2
