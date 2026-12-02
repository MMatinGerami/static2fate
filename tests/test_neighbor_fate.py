import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from static2fate.annexin import COLUMNS, HEADS, issue_reference, reference_model
from static2fate.annexin_audit import evaluate, field_metrics
from static2fate.neighbor_context import INPUTS, LOCAL, MOTION, local_context
from static2fate.plate_validation import KEY

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def positions(rows):
    return pd.DataFrame([(*row, row[0] * 10, 12, 8, 3) for row in rows], columns=INPUTS)


def test_relative_neighbor_step_and_common_translation():
    tracks = positions([(1, 4, 0, 0), (1, 5, 4, 0), (2, 4, 0, 20), (2, 5, 4, 16)])
    base = local_context(tracks).set_index("particle")
    np.testing.assert_allclose(
        base.loc[1, ["count_log", "nearest_scaled", "area_log"]], [np.log(2), 0.25, np.log(21)]
    )
    np.testing.assert_allclose(base.loc[1, MOTION], [np.log(5), 4.0])
    assert base.at[1, "linked_fraction"] == 1
    tracks.loc[tracks.frame.eq(5), ["y", "x"]] += [3, 10]
    shifted = local_context(tracks.sample(frac=1, random_state=4)).set_index("particle")
    pd.testing.assert_frame_equal(base[LOCAL + MOTION], shifted[LOCAL + MOTION])
    assert shifted.at[1, "own_step_log"] > base.at[1, "own_step_log"]


def test_radius_includes_late_neighbors_and_missing_velocity_stays_unknown():
    tracks = positions([(1, 4, 0, 0), (1, 5, 0, 0), (2, 5, 0, 64), (3, 5, 0, -64.01), (3, 6, 0, 0)])
    out = local_context(tracks).set_index("particle")
    assert out.at[1, "nearest_scaled"] == 1 and out.at[1, "linked_fraction"] == 0
    assert out.at[2, "own_previous"] == 0 and pd.isna(out.at[2, "linked_fraction"])
    assert out.loc[[1, 2], MOTION].isna().all().all()
    assert out.at[3, "count_log"] == 0 and out.loc[3, LOCAL[1:]].isna().all()
    with pytest.raises(ValueError, match="unique"):
        local_context(pd.concat([tracks, tracks.iloc[:1]]))
    with pytest.raises(ValueError, match="nonnegative"):
        local_context(tracks.iloc[[0, 1]].assign(area=-1))


def test_shuffle_stays_within_field_and_predecessor_strata(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    shuffle = importlib.import_module("99_neighbor_fate_audit").shuffled_scores
    frame = pd.DataFrame(
        dict(
            plate="P",
            well="W",
            field=["A"] * 4 + ["B"] * 2,
            own_previous=[1, 1, 0, 0, 1, 1],
            own_logit=np.arange(6) / 5,
            neighbor_logit=np.arange(6) / 4,
        )
    )
    perm = logit(shuffle(frame, 12)) - frame.own_logit.to_numpy()[:, None]
    for pair in [[0, 1], [2, 3], [4, 5]]:
        np.testing.assert_allclose(
            np.sort(perm[pair], axis=0),
            np.tile(frame.neighbor_logit.to_numpy()[pair, None], (1, 12)),
            atol=1e-14,
        )
    assert not np.allclose(perm[0], 0)
    with pytest.raises(ValueError, match="stratum"):
        shuffle(frame.assign(field=None))


def test_field_metrics_credit_ties_and_retain_single_class_probability_error():
    y = [False, True, True, False]
    p = np.array([[0.4, 0.1], [0.4, 0.7], [0.9, 0.65], [0.15, 0.85]])
    auroc, brier = field_metrics(y, p)
    np.testing.assert_allclose(auroc, [roc_auc_score(y, col) for col in p.T])
    np.testing.assert_allclose(brier, ((p - np.array(y)[:, None]) ** 2).mean(0))
    auc, err = field_metrics([0] * 4, p)
    assert np.isnan(auc).all()
    np.testing.assert_allclose(err, (p**2).mean(0))


def observation(track, minute, area=100, hoechst=100):
    values = {c: 7.0 for c in COLUMNS}
    values.update(eccentricity=0.5, solidity=0.6, area=area, hoechst_nuc_mean=hoechst)
    return dict(plate="P", well="01", field="01", track=track, dose_nM=4.88, minute=minute, **values)


def test_frozen_issue_status_and_future_blinding():
    records = pd.DataFrame(
        [
            observation("gap", 0),
            observation("gap", 120),
            observation("absent", 0),
            observation("cross", 0),
            observation("cross", 90, 40, 220),
            observation("cross", 120),
            observation("boundary", 0),
            observation("boundary", 120, 50, 201),
            observation("missing", 0, hoechst=np.nan),
            observation("missing", 120),
            observation("late", 120),
        ]
    )
    records.loc[records.track.eq("gap"), "cl561_ring_mean"] = np.nan
    pred = issue_reference(records).set_index("track").sort_index()
    assert pred.status.to_dict() == {
        "absent": "missing_two_hour_markers",
        "boundary": "issued",
        "cross": "observed_crossing",
        "gap": "issued",
        "missing": "missing_opening_markers",
    }
    assert pred.loc[pred.status.ne("issued"), list(HEADS)].isna().all().all()
    assert np.isfinite(pred.loc[pred.status.eq("issued"), list(HEADS)]).all().all()
    future = pd.concat([records, pd.DataFrame([observation("gap", 150, 1, 9999)])]).assign(
        annexin_positive=True
    )
    pd.testing.assert_frame_equal(pred, issue_reference(future).set_index("track").sort_index())


def test_evaluate_keeps_unmeasured_and_separates_controls():
    digest = reference_model()[1]
    frame = pd.DataFrame(
        dict(
            plate=["P"] * 6 + ["Q"],
            well=["a", "a", "a", "b", "b", "c", "a"],
            field="f",
            track=["01", "02", "03", "01", "02", "01", "01"],
            dose_nM=[1, 1, 1, 1, 1, 0, 1],
            status=["issued"] * 7,
            model_sha256=digest,
            opening=0.5,
            history=[0.2, 0.8, 0.99, 0.1, 0.9, 0.4, 0.7],
        )
    )
    labels = frame.iloc[[0, 1, 3, 4, 5]][KEY].assign(annexin_positive=[0, 1, 0, 1, 1])
    out = evaluate(frame, labels).set_index(["plate", "cohort", "metric"])
    r = out.loc["P", "treated", "auroc"]
    assert (r.issued, r.measured, r.positive, r.wells, r.history, r.delta) == (5, 4, 2, 2, 1, 0.5)
    assert r.ci_low == r.ci_high == 0.5
    assert np.isnan(out.loc[("P", "vehicle", "auroc"), "history"])
    assert out.loc[("P", "vehicle", "brier"), "history"] == pytest.approx(0.36)
    assert pd.isna(out.loc[("P", "vehicle", "brier"), "ci_low"])
    assert out.loc[("Q", "treated", "brier"), "measured"] == 0
    for bad in [
        frame.assign(model_sha256=None),
        frame.assign(status="other"),
        frame.assign(history=1.2),
        frame.assign(dose_nM=[1, 2, 1, 1, 1, 0, 1]),
        pd.concat([frame, frame.iloc[:1]]),
    ]:
        with pytest.raises(ValueError):
            evaluate(bad, labels)
    for bad in [
        labels.assign(annexin_positive=3),
        labels.assign(plate="unknown"),
        pd.concat([labels, labels.iloc[:1]]),
    ]:
        with pytest.raises(ValueError):
            evaluate(frame, bad)


def test_csv_parquet_cli_roundtrip_preserves_ids_and_issued_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    cmd = importlib.import_module("100_annexin_validation")
    records = pd.DataFrame([observation("001", 0), observation("001", 120)])
    records.to_csv(tmp_path / "records.csv", index=False)
    monkeypatch.setattr(
        "sys.argv",
        ["score", "issue", str(tmp_path / "records.csv"), "--out", str(tmp_path / "issued.parquet")],
    )
    cmd.main()
    issued = pd.read_parquet(tmp_path / "issued.parquet")
    assert issued.track.tolist() == ["001"]
    with pytest.raises(FileExistsError):
        cmd.main()
    issued[KEY].assign(annexin_positive=0).to_csv(tmp_path / "labels.csv", index=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "score",
            "evaluate",
            str(tmp_path / "issued.parquet"),
            str(tmp_path / "labels.csv"),
            "--out",
            str(tmp_path / "audit.csv"),
        ],
    )
    cmd.main()
    assert pd.read_csv(tmp_path / "audit.csv").measured.tolist() == [1, 1]
