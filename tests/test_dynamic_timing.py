import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from static2fate.plate_validation import KEY, MINUTES
from static2fate.timing import (
    GREEN,
    MODEL,
    SHAPE,
    cell_shapes,
    load_timing_model,
    measurement_panel,
    running_field_ranks,
    score_timing_tracks,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return [
        importlib.import_module(n)
        for n in [
            "68_timing_updates",
            "69_timing_replay",
            "71_vicar_reporter",
            "72_reporter_timing",
            "73_score_timing",
        ]
    ]


def observations():
    rows = []
    for track in [1, 2, 3]:
        for minute in [0, 30, 120, 330, 360]:
            if (track, minute) in [(2, 0), (3, 120)]:
                continue
            rows.append(
                [
                    "plate",
                    "well",
                    "field",
                    track,
                    minute,
                    100 + track + minute / 60,
                    0.6,
                    0.9,
                    0.8,
                    20 + minute * track,
                    50 + minute * track,
                ]
            )
    return pd.DataFrame(rows, columns=KEY + ["minute", *SHAPE, *GREEN])


@pytest.mark.parametrize(
    "filename", ["vicar_shape_timing_v1.json", "vicar_shape_rank_v1.json", "vicar_caspase_timing_v1.json"]
)
def test_scoring_only_uses_available_images_and_complete_endpoints(filename):
    records = observations()
    model = load_timing_model(MODEL.with_name(filename))
    full = score_timing_tracks(records, model)
    prefix = score_timing_tracks(records[records.minute <= 120], model)
    pd.testing.assert_frame_equal(full[full.minute <= 120], prefix)
    assert 2 not in full.track.values
    assert set(full.loc[full.minute.eq(120), "track"]) == {1}
    assert set(full.loc[full.minute.eq(360), "track"]) == {1, 3}
    if model["schema"] == "static2fate.shape_caspase_timing.v1":
        assert set(full.minute) == {120, 360}
        assert score_timing_tracks(records[records.minute.eq(0)], model).empty
    else:
        assert set(full.minute) == {0, 30, 120, 330, 360}


def test_model_input_contract(tmp_path):
    model = load_timing_model()
    model["measurements"].reverse()
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="contract"):
        load_timing_model(path)
    frame = observations()
    with pytest.raises(ValueError, match="duplicate"):
        measurement_panel(pd.concat([frame, frame.iloc[:1]]), SHAPE)
    with pytest.raises(ValueError, match="missing columns"):
        measurement_panel(frame.drop(columns=SHAPE[0]), SHAPE)
    with pytest.raises(ValueError, match="nonnegative"):
        measurement_panel(frame.assign(solidity=-1), SHAPE)
    with pytest.raises(ValueError, match="time"):
        measurement_panel(frame.assign(minute=31), SHAPE)


def test_two_hour_nuclear_reference_accepts_measurements_without_labels():
    model = load_timing_model(MODEL.with_name("vicar_nuclear_timing_2h_v1.json"))
    data = observations().assign(area=lambda d: 1500 - d.minute, hoechst_nuc_mean=lambda d: 220 + 0.1 * d.minute)
    data = data[KEY + ["minute", "area", "hoechst_nuc_mean"]]
    score = score_timing_tracks(data, model)
    assert score[["minute", "track"]].to_numpy().tolist() == [[120, 1]]
    pd.testing.assert_frame_equal(score, score_timing_tracks(data[data.minute <= 120], model))
    assert 0 < score.score.item() < 1


def test_running_ranks_respect_field_membership_ties_and_gaps():
    data = pd.DataFrame(
        [
            ("a", "w", "f", 1, 0, 1.0),
            ("a", "w", "f", 2, 0, 1.0),
            ("a", "w", "f", 1, 30, np.nan),
            ("a", "w", "f", 2, 30, 4.0),
            ("a", "w", "f", 1, 60, 3.0),
            ("a", "w", "f", 2, 60, 1.0),
            ("b", "w", "f", 3, 60, 5.0),
        ],
        columns=KEY + ["minute", "score"],
    )
    ranks = running_field_ranks(data)
    after = ranks[ranks.minute.eq(60)].set_index("track")
    np.testing.assert_allclose(after.field_rank, [0.75, 0.25, 0.5])
    np.testing.assert_allclose(after.running_rank, [0.625, 1.25 / 3, 0.5])
    assert after.updates.tolist() == [2, 3, 1]
    pd.testing.assert_frame_equal(ranks[ranks.minute.le(30)], running_field_ranks(data[data.minute.le(30)]))
    with pytest.raises(ValueError, match="duplicate"):
        running_field_ranks(pd.concat([data, data.iloc[:1]]))


def test_cell_shape_and_reporter_share_only_same_frame(scripts):
    _, _, reporter, _, _ = scripts
    labels = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0]])
    image = np.array([[10, 10, 10], [12, 18, 10], [1, 2, 10]])
    table = reporter.reporter_frame(image, labels)
    assert table.track.tolist() == [1, 2]
    np.testing.assert_allclose(table.caspase_mean, [5, 0])
    np.testing.assert_allclose(table.caspase_p90, [7.4, 0])
    np.testing.assert_allclose(table.green_background, [10, 10])
    np.testing.assert_allclose(cell_shapes(labels, 2).cell_area_um2, [0.5, 0.5])
    assert reporter.reporter_frame(image, labels * 0).empty
    with pytest.raises(ValueError, match="background"):
        reporter.reporter_frame(image, labels + 1)


def test_two_hour_lead_and_empty_paired_fields(scripts):
    _, audit, _, runner, _ = scripts
    base = pd.DataFrame(
        dict(
            plate="p",
            well="w",
            line="A",
            field="f",
            track=range(5),
            minute=120,
            visible=[True, True, True, False, True],
            known=[True, True, True, True, False],
            death_minute=[239, 240, 900, 600, 720],
            death_type=[1, 1, 2, 1, 3],
            by_12h=[True, True, False, True, True],
            shape=[0.8, 0.2, 0.8, 0.3, 0.1],
            reporter=[0.2, 0.8, 0.2, 0.3, 0.1],
        )
    )
    summary, effects = runner.evaluate(base)
    row = summary[(summary.death_type == "all") & (summary.method == "reporter")].iloc[0]
    assert (row.cells, row.early, row.auroc) == (2, 1, 1.0)
    effect = effects[(effects.death_type == "all") & effects.metric.eq("auroc")]
    assert effect.estimate.tolist() == [1.0]
    assert "equal_line_mean" not in set(effects.line)
    assert runner.evaluate(base.assign(visible=False))[0].empty
    assert audit.paired_effects(base.iloc[:0], "shape", "reporter", "empty", 120) == []
    assert audit.concordance(np.array([1, 1, 3]), np.array([4, 2, 2])) == 0.75
    assert np.isnan(audit.concordance(np.array([1, 1]), np.array([1, 2])))


def test_held_line_labels_do_not_change_its_predictions(scripts):
    study = scripts[0]
    lines = np.repeat(["A", "B", "C"], 6)
    truth = pd.DataFrame(
        dict(
            plate=lines,
            line=lines,
            well="w",
            field=lines,
            track=np.arange(len(lines)),
            death_type=1,
            death_minute=np.tile([600, 900], len(lines) // 2),
        )
    )
    panel = np.random.default_rng(42).uniform(0, 2, (len(truth), len(MINUTES), 6))
    original = study.held_predictions(truth, panel)[0]
    held = truth.line.eq("C")
    truth.loc[held, "death_minute"] = 1500 - truth.loc[held, "death_minute"]
    changed = study.held_predictions(truth, panel)[0]
    np.testing.assert_array_equal(
        original.loc[original.line.eq("C"), study.METHODS], changed.loc[changed.line.eq("C"), study.METHODS]
    )


@pytest.mark.parametrize("ext", [".csv", ".parquet"])
def test_score_command_preserves_provenance_and_existing_output(scripts, monkeypatch, tmp_path, ext):
    cli = scripts[-1]
    src, dest = tmp_path / ("input" + ext), tmp_path / ("scores" + ext)
    data = observations().assign(track=lambda x: x.track.map(lambda i: f"{i:03d}"))
    if ext == ".csv":
        data.to_csv(src, index=False)
    else:
        data.to_parquet(src, index=False)
    monkeypatch.setattr(sys, "argv", ["score", str(src), "--model", str(MODEL), "--out", str(dest)])
    cli.main()
    actual = pd.read_parquet(dest) if ext == ".parquet" else pd.read_csv(dest, dtype={"track": str})
    assert set(actual.track) == {"001", "003"}
    assert actual.model_sha256.unique().tolist() == [hashlib.sha256(MODEL.read_bytes()).hexdigest()]
    assert actual.model_schema.unique().tolist() == ["static2fate.shape_timing.v1"]
    expected = running_field_ranks(score_timing_tracks(data, load_timing_model()))
    np.testing.assert_allclose(actual.score, expected.score)
    with pytest.raises(SystemExit):
        cli.main()


def test_field_sign_flips_weight_lines_and_keep_unestimable_comparisons(scripts):
    test = importlib.import_module("75_reporter_multiplicity").signed_field_test
    index = pd.MultiIndex.from_tuples([("A", "1"), ("A", "2"), ("B", "1"), ("C", "1")], names=["line", "field"])
    deltas = pd.Series([0.1, 0.3, 0.5, -0.1], index=index)
    n, effect, p = test(deltas)
    assert n == 4 and effect == pytest.approx(0.2)
    assert 0 < p <= 1
    assert test(deltas.sample(frac=1, random_state=4)) == (n, effect, p)
    assert test(0 * deltas)[2] == 1
    assert np.isnan(test(deltas.iloc[:-1])[1:]).all()
