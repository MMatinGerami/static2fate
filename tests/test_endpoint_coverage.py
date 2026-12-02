import importlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from static2fate.annexin import reference_model
from static2fate.annexin_audit import endpoint_bounds
from static2fate.plate_validation import KEY

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("101_endpoint_coverage")


def scores():
    return pd.DataFrame(
        dict(
            plate="p",
            well=["a", "a", "a", "b", "b"],
            field=["x", "x", "y", "x", "x"],
            track=["1", "2", "3", "1", "2"],
            dose_nM=1.0,
            status="issued",
            model_sha256=reference_model()[1],
            opening=[0.8, 0.2, 0.3, 0.85, 0.7],
            history=[0.6, 0.5, 0.5, 0.7, 0.3],
        )
    )


def observed_delta(rows, labels):
    delta = (rows.history - labels) ** 2 - (rows.opening - labels) ** 2
    return rows.assign(delta=delta).groupby(["well", "field"]).delta.mean().groupby("well").mean().mean()


def test_bounds_equal_enumeration_with_unequal_fields_and_repeated_track_ids():
    rows = scores()
    labels = rows.iloc[[0, 3]][KEY].assign(annexin_positive=[True, False])
    res = endpoint_bounds(rows, labels).iloc[0]
    completions = [np.array([1, a, b, 0, c]) for a, b, c in product([0, 1], repeat=3)]
    deltas = [observed_delta(rows, y) for y in completions]
    np.testing.assert_allclose([res.lower, res.upper], [min(deltas), max(deltas)])
    assert (res.issued, res.measured, res.fields, res.wells) == (5, 2, 3, 2)
    all_known = rows[KEY].assign(annexin_positive=completions[0])
    exact = endpoint_bounds(rows, all_known).iloc[0]
    np.testing.assert_allclose([exact.lower, exact.upper, exact.width], [deltas[0], deltas[0], 0], atol=1e-14)
    # A withheld cohort has no average Brier error, a measured-free issued cohort can still have bounds.
    withheld = rows.assign(status="observed_crossing", opening=np.nan, history=np.nan)
    empty = endpoint_bounds(withheld, labels).iloc[0]
    assert empty.issued == 0 and np.isnan(empty.lower) and np.isnan(empty.upper)
    unknown = endpoint_bounds(rows, labels.iloc[:0]).iloc[0]
    assert unknown.measured == 0 and unknown.width >= res.width


def test_new_cli_bounds_keeps_vehicle_and_plate_separate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    cli = importlib.import_module("100_annexin_validation")
    treated = scores()
    duplicate_ids = pd.concat([treated, treated.assign(plate="q", dose_nM=0)])
    duplicate_ids.to_parquet(tmp_path / "scores.parquet", index=False)
    treated[KEY].assign(annexin_positive=0).to_csv(tmp_path / "endpoints.csv", index=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "score",
            "bounds",
            str(tmp_path / "scores.parquet"),
            str(tmp_path / "endpoints.csv"),
            "--out",
            str(tmp_path / "bounds.csv"),
        ],
    )
    cli.main()
    out = pd.read_csv(tmp_path / "bounds.csv").set_index(["plate", "cohort"])
    assert out.loc[("q", "vehicle"), "measured"] == 0 and out.loc[("q", "vehicle"), "width"] > 0
    assert out.loc[("p", "treated"), "width"] == 0
    with pytest.raises(FileExistsError):
        cli.main()


def test_reciprocal_matches_require_both_margins_and_eight_pixel_distance(study):
    def nuclei(xs, ids):
        return pd.DataFrame(dict(x=xs, y=0.0, particle=ids))

    solo = nuclei([0], [1])
    assert study.matched_particles(solo, nuclei([8], [100])).tolist() == [100]
    assert study.matched_particles(solo, nuclei([8.01], [100])).isna().all()
    assert study.matched_particles(solo, nuclei([2, 8], [100, 101])).isna().all()
    assert study.matched_particles(nuclei([0, 7], [1, 2]), nuclei([1], [100])).isna().all()
    assert study.matched_particles(solo, solo.iloc[:0]).isna().all()
    with pytest.raises(ValueError, match="one observation"):
        study.matched_particles(pd.concat([solo, solo]), solo)


def test_proxy_groups_preserve_original_calls_and_handle_no_tracks_or_stain(study):
    cases = pd.DataFrame(
        dict(
            official=pd.array([True, False, None, None, None, None, None], dtype="boolean"),
            registered=[1, 1, 1, 1, 1, 1, 0],
            seen_at_fixation=[True, True, False, False, True, None, None],
            new_id_match=[False, False, True, False, False, None, None],
            annexin_cyto_p90=[11, 10, 9, 15, np.nan, np.nan, np.nan],
        )
    )
    cases["registered"] = cases.registered.astype(bool)
    result = study.classify(cases, 10)
    assert result.reason.tolist() == [
        "official",
        "official",
        "unclaimed_geometric_match",
        "other_mask_only",
        "no_mask_readout",
        "absent_last_live",
        "no_registered_field",
    ]
    assert result.geometric_expansion.iloc[:3].tolist() == [True, False, False]
    assert result.geometric_expansion.iloc[3:].isna().all()
    assert result.mask_expansion.iloc[:4].tolist() == [True, False, False, True]
    assert result.mask_expansion.iloc[4:].isna().all() and result.official.count() == 2
    with pytest.raises(ValueError, match="original terminal labels"):
        study.classify(cases, 11)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_prevalence_constrained_limits_match_every_assignment(study, k):
    rows = scores()
    y = np.array([1, np.nan, np.nan, 0, np.nan])
    diffs = []
    for assignment in product([0, 1], repeat=3):
        if sum(assignment) == k:
            full = y.copy()
            full[np.isnan(y)] = assignment
            diffs.append(((rows.history - full) ** 2 - (rows.opening - full) ** 2).mean())
    result = study.fixed_count_limits(rows.opening.to_numpy(), rows.history.to_numpy(), y, k)
    np.testing.assert_allclose(
        [result["lower"], result["upper"], result["expected"]],
        [min(diffs), max(diffs), np.mean(diffs)],
        atol=1e-14,
    )


def test_prevalence_fallback_uses_own_well_and_rounds_half_up(study):
    a = scores().iloc[:3].assign(official=pd.array([True, False, None], dtype="boolean"))
    fields, summary = study.prevalence_sensitivity(a)
    out = fields.set_index("field")
    assert out.loc["y", "well_fallback"] and out.loc["y", "assumed_extra_positive"] == 1
    assert summary.well_fallback_cells.item() == 1
    with pytest.raises(ValueError, match="both field and well"):
        study.prevalence_sensitivity(a.assign(official=pd.array([None] * 3, dtype="boolean")))
