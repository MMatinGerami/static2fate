import importlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return [importlib.import_module(m) for m in ["61_vicar_subset", "62_vicar_replay", "63_annexin_field_audit"]]


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_sampled_tiff_reads_real_page_numbers(modules, compression):
    download, _, _ = modules
    pixels = np.arange(25 * 16 * 16, dtype=np.uint16).reshape(25, 16, 16)
    raw = io.BytesIO()
    tifffile.imwrite(raw, pixels, photometric="minisblack")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as z:
        z.writestr("image.tif", raw.getvalue())
    with zipfile.ZipFile(buf) as z:
        got = download.sampled_pages(z, "image.tif", [0, 10, 20])
    np.testing.assert_array_equal(got, pixels[[0, 10, 20]])


def test_refused_range_never_reads_whole_archive(monkeypatch, modules):
    download, _, _ = modules

    class FullResponse:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, *args):
            pytest.fail("unexpected full download")

    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **kw: FullResponse())
    with pytest.raises(ValueError, match="byte range"):
        download.get_range("https://example.org/data.zip", 0, 10)


def test_nucleus_matches_are_unique_and_use_raw_signal(modules):
    _, v, _ = modules
    nucleus = np.array([[1, 1, 1, 0, 2, 2], [3, 3, 0, 4, 4, 4], [0, 0, 0, 0, 0, 0]])
    cell = np.array([[5, 5, 0, 0, 6, 6], [6, 6, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    raw = np.arange(18).reshape(3, 6)
    table = v.match_nuclei(nucleus, cell, raw)
    assert table.track.tolist() == [5, 6, 6, 0]
    kept, passing = v.unique_matches(table, 0.6)
    assert (len(kept), passing) == (1, 3)
    assert kept.iloc[0].hoechst_nuc_mean == 1
    assert kept.iloc[0].area == pytest.approx(3 / v.LENGTH_SCALE**2)
    assert v.unique_matches(table, 0.8)[0].empty


def test_external_window_uses_absolute_death_times(modules):
    _, v, _ = modules
    g = pd.DataFrame(
        dict(
            valid_baseline=True,
            crossing_minute=np.nan,
            complete_grid=True,
            last_observed_minute=360,
            outcome="no_alert",
            death_type=[1, 2, 3, 1],
            death_minute=[420, 740, 420, 710],
            first_alert_minute=[0, 5, 0, 300],
        )
    )
    assert v.stats(g, start_hour=6)["annotated_deaths_6h"] == 2
    assert v.stats(g, start_hour=6)["death_warned_30_to_60"] == 2
    assert v.stats(g, start_hour=0)["annotated_deaths_6h"] == 0


def test_pair_decomposition_includes_pure_fields_and_ties(modules):
    _, _, audit = modules
    group = pd.DataFrame(dict(field=["a", "a", "b", "b"], annexin_positive=[True, False, True, True]))
    for method in audit.METHODS:
        group[method] = [0.5, 0.5, 0.1, 0.9]
    row = audit.audit_well(group)[0]
    assert (row["pairs"], row["inside_pairs"], row["outside_pairs"]) == (3, 1, 2)
    assert row["equal_field_auroc"] == row["within_well"] == 0.5
    assert row["within_contribution"] + row["between_contribution"] == pytest.approx(row["within_well"])


def test_held_fields_do_not_affect_pairwise_fit(modules):
    _, _, audit = modules
    x = np.arange(20, dtype=float).reshape(10, 2)
    x[1, 0] = np.nan
    train = np.arange(10) < 6
    fields = np.array(list("aaabbbcccc"))
    labels = np.array([0, 1] * 5, dtype=bool)
    scores = audit.pairwise_scores(x, train, labels, fields)
    labels[~train] = ~labels[~train]
    x[-1, :] = -10000
    np.testing.assert_allclose(scores[:-1], audit.pairwise_scores(x, train, labels, fields)[:-1])


def test_marker_components_require_both_thresholds_in_same_frame(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = importlib.import_module("65_vicar_markers")
    frame = pd.DataFrame(
        dict(
            plate="p",
            well="w",
            field="f",
            track=1,
            minute=[0, 30, 60],
            area=[100, 40, 90],
            hoechst_nuc_mean=[100, 110, 220],
        )
    )
    cells = frame[audit.KEY].drop_duplicates().assign(death_minute=418, death_type=1)
    summary = audit.component_counts(frame, cells, start_hour=6).iloc[0]
    assert summary.small and summary.bright and not summary.crossed
    assert summary.observed_near_death


def test_timing_excludes_ambiguous_deaths_and_future_images(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    run = importlib.import_module("66_vicar_death_timing")
    frame = pd.DataFrame(
        [("plate", "well", "field", t, m, 500.0, 100.0 + t, 100.0 + t) for t in range(5) for m in [0, 120, 180]],
        columns=run.KEY + ["minute", "dose_nM", "area", "hoechst_nuc_mean"],
    )
    truth = (
        frame[run.KEY]
        .drop_duplicates()
        .assign(line="L", death_type=[1, 1, 3, 2, 1], death_minute=[120, 720, 240, 750, np.nan])
    )
    a, baseline, history = run.landmark(frame, truth)
    assert a.known.tolist() == [False, True, False, True, False]
    assert a.loc[a.known, "by_12h"].tolist() == [True, False]
    frame.loc[frame.minute == 180, "area"] = 0.01
    b, new_baseline, new_history = run.landmark(frame, truth)
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(baseline, new_baseline)
    np.testing.assert_array_equal(history, new_history)


def test_timing_fit_cannot_learn_held_line_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    run = importlib.import_module("66_vicar_death_timing")
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        dict(line=np.repeat(["a", "b", "c"], 8), known=True, eligible=True, by_12h=[False, True] * 12)
    )
    x = rng.normal(size=(24, 2))
    h = rng.normal(size=(24, 6))
    original = run.fit_held_lines(data, x, h)
    held = data.line == "a"
    data.loc[held, "by_12h"] = ~data.loc[held, "by_12h"]
    altered = run.fit_held_lines(data, x, h)
    pd.testing.assert_frame_equal(
        original.loc[held, ["baseline", "history"]], altered.loc[held, ["baseline", "history"]]
    )


def test_cumulative_marker_retains_the_original_baseline(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    run = importlib.import_module("65_vicar_markers")
    monkeypatch.setattr(run, "OUT", tmp_path)
    for h, areas, levels in [(0, [100, 70], [100, 150]), (6, [70, 60], [150, 180]), (12, [60, 45], [180, 205])]:
        path = tmp_path / "vicar" / f"from_{h}h"
        path.mkdir(parents=True)
        obs = pd.DataFrame(
            dict(
                plate="p",
                well="st",
                field="1",
                track=1,
                line="DU145",
                minute=[0, 360],
                area=areas,
                hoechst_nuc_mean=levels,
                field_background=10,
            )
        )
        obs.to_parquet(path / "all_matched_observations.parquet")
        if h == 0:
            truth = (
                obs[run.KEY]
                .drop_duplicates()
                .assign(line="DU145", model="relative", overlap=0.6, death_type=1, death_minute=1080)
            )
            truth.to_parquet(path / "first_alerts.parquet")
    counts = run.cumulative_du145()
    assert counts.measured_crossings.tolist() == [1, 1]
    assert counts.crossed_by_annotated_death.tolist() == [1, 1]
