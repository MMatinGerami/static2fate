import importlib
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from static2fate.nuclear_tracking import assign_candidates, detect_prefix, track_observations

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return [
        importlib.import_module(s)
        for s in ["77_online_nuclear", "78_online_nuclear_audit", "79_vicar_registration"]
    ]


def synthetic_movie(n=41):
    y, x = np.ogrid[:64, :64]
    frames = []
    for i in range(n):
        image = np.zeros((64, 64), dtype=np.uint16)
        image[(x - 16 - i // 12) ** 2 + (y - 15) ** 2 < 32] = 220 + i
        image[(x - 42) ** 2 + (y - 41) ** 2 < 40] = 285 - i
        frames.append(image)
    return np.stack(frames)


def test_past_linkage_and_sparse_acquisition_use_identical_landmark_pixels(modules):
    movie = synthetic_movie()
    dense = detect_prefix(movie)
    sparse = detect_prefix(movie[::10], interval=30)
    pd.testing.assert_frame_equal(dense[dense.minute.mod(30).eq(0)].reset_index(drop=True), sparse)
    for cadence in [3, 30]:
        tracks = track_observations(dense, cadence)
        previous = track_observations(dense[dense.minute <= 60], cadence)
        kd = ["minute", "label", "track"]
        pd.testing.assert_frame_equal(
            previous[kd].sort_values(kd).reset_index(drop=True),
            tracks.loc[tracks.minute <= 60, kd].sort_values(kd).reset_index(drop=True),
        )
        assert tracks.groupby("minute").size().tolist() == [2, 2, 2, 2, 2]
    models = modules[0].frozen_models()
    first = modules[0].score_field(sparse, 30, "p", "w", "f", models)[0]
    second = modules[0].score_field(dense, 30, "p", "w", "f", models)[0]
    pd.testing.assert_frame_equal(first, second)


def test_assignment_matches_trackpy_objective_and_handles_large_fields():
    from trackpy.linking.subnetlinker import subnet_linker_recursive

    class Point:
        def __init__(self, id, t):
            self.uuid = id
            self.t = t
            self.forward_cands = []

    rng = np.random.default_rng(42)
    for n in [2, 6, 36]:
        src = [Point(i, 0) for i in range(n)]
        dst = [Point(i, 1) for i in range(n)]
        for i, s in enumerate(src):
            s.forward_cands = sorted(
                [(d, rng.random()) for d in dst if abs(d.uuid - i) <= 2], key=lambda pair: pair[1]
            )
        a, b = assign_candidates(set(src), set(dst), 1, max_size=30)
        assert sorted(s.uuid for s in a if s is not None) == list(range(n))
        assert sorted(s.uuid for s in b if s is not None) == list(range(n))
        if n < 30:
            original = dict(zip(*subnet_linker_recursive(set(src), set(dst), 1), strict=True))
            assert all(original[s] is d for s, d in zip(a, b, strict=True) if s is not None)
    a, b = Point(1, 0), Point(2, 4)
    a.forward_cands = [(b, 0.1)]
    assert assign_candidates({a}, {b}, 1) == ([a, None], [None, b])


def test_identity_switch_keeps_outcome_of_opening_nucleus(modules):
    replay, audit, _ = modules
    data = detect_prefix(synthetic_movie()[::10], interval=30)
    pred, obs = replay.score_field(data, 30, "Vicar-A", "w", "f", replay.frozen_models())
    refs = obs.drop(columns=["track", "cadence"]).assign(source=obs.track + 10)
    ids = sorted(refs.source.unique())
    endpoint = refs.minute.eq(120)
    refs.loc[endpoint, "source"] = refs.loc[endpoint, "source"].map(dict(zip(ids, ids[::-1], strict=True)))
    truth = pd.DataFrame(dict(field="f", source=ids, death_type=[1, 2], death_minute=[240, 900]))
    got = audit.attach_reference(pred, obs, refs, truth, replay.load_timing_model(replay.NUCLEAR)).sort_values(
        "track"
    )
    assert got.switched.all() and got.any_switch.all()
    assert got.lead_2h.all() and got.death_minute.tolist() == [240, 900]
    assert got.by_12h.tolist() == [True, False]
    assert got.issued_update.all()
    _, _, tests = audit.evaluate(got.assign(lead_2h=False, known=False))
    assert len(tests) == 2 and tests.p_value.isna().all()


def test_registration_rejects_relabelled_fields(modules):
    reg = modules[-1]
    a = np.eye(10, dtype=bool)
    b = a[::-1]
    result = reg.check_fields({"a": [a, a], "b": [b, b]}, {"a": [a, a], "b": [b, b]})
    assert result.passed.all()
    assert not reg.check_fields({"a": [a, a], "b": [b, b]}, {"a": [b, b], "b": [a, a]}).passed.any()


def test_raw_movie_command_fallback_and_future_independence(modules, tmp_path):
    replay = modules[0]
    image = synthetic_movie()[::10]
    image[4] = 0
    args = Namespace(
        input=tmp_path / "raw.tif",
        out=tmp_path / "scores.csv",
        interval=30,
        cadence=30,
        plate="p",
        well="w",
        field="f",
    )
    tifffile.imwrite(args.input, image, photometric="minisblack")
    replay.score_movie(args)
    first = pd.read_csv(args.out)
    assert len(first) == 2 and first.updated.isna().all() and first.changes.isna().all()
    np.testing.assert_array_equal(first.fallback, first.opening)
    assert first.updated_model_sha256.str.len().eq(64).all()
    with pytest.raises(FileExistsError):
        replay.score_movie(args)
    tifffile.imwrite(args.input, np.concatenate([image, image[:1]]), photometric="minisblack")
    args.out = tmp_path / "again.csv"
    replay.score_movie(args)
    pd.testing.assert_frame_equal(first, pd.read_csv(args.out))
    args.out = tmp_path / "empty.parquet"
    tifffile.imwrite(args.input, image * 0, photometric="minisblack")
    replay.score_movie(args)
    assert pd.read_parquet(args.out).empty


def test_phase_verification_requires_both_directions_at_both_times(modules):
    phase = importlib.import_module("81_vicar_phase_registration")
    rng = np.random.default_rng(42)
    phases = np.stack([[phase.phase_ranks(rng.random((64, 64))) for _ in range(4)] for _ in range(2)])
    assert phase.verify(phases, phases).passed.all()
    switched = phases.copy()
    switched[1] = switched[1, [1, 0, 2, 3]]
    result = phase.verify(phases, switched)
    assert result.passed.tolist() == [False, False, True, True]


def test_raw_cli_refuses_interleaved_channels(modules, tmp_path):
    replay = modules[0]
    movie = synthetic_movie()[::10]
    path = tmp_path / "multichannel.ome.tif"
    tifffile.imwrite(path, np.stack([movie, movie], axis=1), metadata={"axes": "TCYX"}, photometric="minisblack")
    args = Namespace(
        input=path, out=tmp_path / "scores.csv", interval=30, cadence=30, plate="p", well="w", field="f"
    )
    with pytest.raises(ValueError, match="channel or z"):
        replay.score_movie(args)
    assert not args.out.exists()


def test_native_intensity_reference_marks_only_observed_outliers(modules):
    import json

    from static2fate.plate_validation import KEY

    replay = modules[0]
    ref = json.loads(replay.REFERENCE.read_bytes())
    rows = pd.DataFrame([["p", "w", "f", i] for i in range(5)], columns=KEY)
    scores = rows.assign(updated=[0.5, 0.4, 0.6, 0.4, np.nan])
    obs = rows.iloc[:4].assign(minute=120, hoechst_nuc_mean=[0.0, ref["p01"], ref["p99"], ref["p99"] + 200])
    got = replay.describe_intensity(scores, obs)
    assert got.hoechst_outside_reference.iloc[:4].tolist() == [True, False, False, True]
    assert pd.isna(got.hoechst_outside_reference.iloc[4])
    np.testing.assert_array_equal(got.updated, scores.updated)
