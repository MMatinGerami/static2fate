"""Audit selection into the HeLa terminal endpoint and bound paired probability error on all recipients."""

import importlib
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from static2fate.annexin import COLUMNS, issue_reference
from static2fate.annexin_audit import brier_contributions, endpoint_bounds, evaluate
from static2fate.forecast import DATA, OUT, ROOT
from static2fate.plate_validation import KEY

TABLE = ROOT / "results/tables"
READOUT = "annexin_cyto_p90"
CASES = ["official", "geometric_expansion", "mask_expansion"]
plate_data = importlib.import_module("57_warning_transfer")


def matched_particles(live, fixed):
    """Reciprocal centroid matches across fixation, using all detections as competing identities."""
    for frame in [live, fixed]:
        if frame.particle.isna().any() or frame.particle.duplicated().any():
            raise ValueError("one observation required for each particle in a frame")
    xy = live[["x", "y"]].to_numpy(dtype=float)
    end = fixed[["x", "y"]].to_numpy(dtype=float)
    if not np.isfinite(xy).all() or not np.isfinite(end).all():
        raise ValueError("centroid coordinates must be finite")
    if not len(xy) or not len(end):
        return pd.Series(index=live.index, dtype="Int64")
    forward, j = cKDTree(end).query(xy, k=2)
    backward, i = cKDTree(xy).query(end, k=2)
    j = j[:, 0]
    keep = (
        (forward[:, 0] <= 8)
        & (i[j, 0] == np.arange(len(xy)))
        & (forward[:, 1] - forward[:, 0] >= 8)
        & (backward[j, 1] - backward[j, 0] >= 8)
    )
    return pd.Series(fixed.particle.to_numpy()[j], index=live.index, dtype="Int64").where(keep)


def field_readouts(field, cells, first_at_fixation):
    path = DATA.parent / "tracks" / (field + ".parquet")
    meta = json.loads(path.with_suffix(".json").read_text())
    registered = meta["terminal_field"] is not None
    tracks = pd.read_parquet(
        path, columns=["frame", "particle", "label", "x", "y"], filters=[("frame", "in", [13, 14])]
    )
    live = tracks[tracks.frame.eq(13)].copy()
    fixed = tracks[tracks.frame.eq(14)]
    if not registered and (len(fixed) or len(cells)):
        raise ValueError("unexpected terminal detections in an unregistered field")
    live["track"] = field + "_" + live.particle.astype(str)
    target = matched_particles(live, fixed)
    live["geometry_match"] = target.notna()
    live["same_id_match"] = target.eq(live.particle).fillna(False)
    live["new_id_match"] = target.isin(first_at_fixation)
    live["seen_at_fixation"] = live.particle.isin(fixed.particle)
    keep = ["track", "geometry_match", "same_id_match", "new_id_match", "seen_at_fixation", READOUT]
    return registered, live.merge(cells[["label", READOUT]], on="label", how="left", validate="one_to_one")[
        keep
    ]


def classify(cases, threshold):
    """Create sensitivity calls while retaining the original identity standard for official labels."""
    known = cases.official.notna()
    mask = np.isfinite(cases[READOUT])
    if not np.isfinite(threshold) or np.isinf(cases[READOUT]).any():
        raise ValueError("stain values and the frozen cutoff must be finite when present")
    call = cases[READOUT].gt(threshold)
    at_fixation = cases.seen_at_fixation.eq(True).fillna(False)
    if not (known == (mask & at_fixation)).all() or not (cases.loc[known, "official"] == call[known]).all():
        raise ValueError("failed to reproduce the original terminal labels")
    if (mask & ~cases.registered).any():
        raise ValueError("stain measurement requires a registered terminal field")
    cases = cases.copy()
    cases["reason"] = np.select(
        [
            known,
            ~cases.registered,
            cases.seen_at_fixation.isna(),
            ~mask,
            cases.new_id_match.eq(True).fillna(False),
        ],
        [
            "official",
            "no_registered_field",
            "absent_last_live",
            "no_mask_readout",
            "unclaimed_geometric_match",
        ],
        default="other_mask_only",
    )
    cases["geometric_expansion"] = call.where(known | cases.reason.eq("unclaimed_geometric_match")).astype(
        "boolean"
    )
    cases["mask_expansion"] = call.where(mask).astype("boolean")
    return cases


def load_cases():
    archived = pd.read_parquet(OUT / "neighbor_fate/issued.parquet", columns=KEY + ["history"])
    records = plate_data.plate_records(COLUMNS, last_frame=5)
    issued = issue_reference(records[records.well.isin(archived.well.unique())]).query("status=='issued'")
    issued = issued.merge(
        archived, on=KEY, how="outer", validate="one_to_one", suffixes=("", "_archive"), indicator=True
    )
    if not issued["_merge"].eq("both").all() or len(issued) != 8300 or issued.well.nunique() != 15:
        raise ValueError("unexpected reference cohort")
    np.testing.assert_allclose(issued.history, issued.history_archive, atol=1e-12, rtol=0)
    stains = pd.read_parquet(DATA.parent / "cell_annexin.parquet", columns=["well_fov", "label", READOUT])
    original = pd.read_parquet(
        DATA.parent / "fate_labels.parquet", columns=["track", "annexin_positive", "annexin_threshold"]
    )
    thresholds = original.annexin_threshold.unique()
    if len(thresholds) != 1:
        raise ValueError("expected one frozen vehicle threshold")
    starts = pd.read_parquet(DATA.parent / "fate_table.parquet", columns=["well_fov", "first_frame"]).query(
        "first_frame==14"
    )
    groups = []
    for field, part in issued.groupby("field"):
        ids = starts[starts.well_fov.eq(field)].index.str.removeprefix(field + "_").astype(int)
        registered, live = field_readouts(field, stains[stains.well_fov.eq(field)], ids)
        groups.append(
            part.merge(live, on="track", how="left", validate="one_to_one").assign(registered=registered)
        )
    cases = pd.concat(groups, ignore_index=True)
    cases["official"] = cases.track.map(original.set_index("track").annexin_positive).astype("boolean")
    return classify(cases, thresholds[0])


def fixed_count_limits(opening, history, y, positive_missing):
    """Extrema and expectation over assignments of an exact positive count to the missing labels."""
    y = np.asarray(y, dtype=float)
    missing = np.isnan(y)
    if not 0 <= positive_missing <= missing.sum():
        raise ValueError("impossible number of missing positives")
    # Start with missing cells negative. Turning one positive changes its difference by -2*(history-opening).
    d = history - opening
    base = np.sum(d * (history + opening - 2 * np.where(missing, 0, y)))
    changes = np.sort(-2 * d[missing])
    k = positive_missing
    return dict(
        lower=(base + changes[:k].sum()) / len(y),
        upper=(base + changes[::-1][:k].sum()) / len(y),
        expected=(base + (k * changes.mean() if len(changes) else 0)) / len(y),
    )


def prevalence_sensitivity(cases):
    wells = cases.groupby("well").official.agg(["sum", "count"])
    rows = []
    for (well, field), group in cases.groupby(["well", "field"]):
        y = group.official
        n = len(group)
        known = int(y.count())
        pos = int(y.sum())
        num, den = (pos, known) if known else wells.loc[well, ["sum", "count"]]
        if not den:
            raise ValueError("missing both field and well endpoint prevalence")
        missing = n - known
        k = (2 * missing * int(num) + int(den)) // (2 * int(den))
        rows.append(
            dict(
                well=well,
                field=field,
                issued=n,
                measured=known,
                assumed_extra_positive=k,
                well_fallback=known == 0,
                **fixed_count_limits(
                    group.opening.to_numpy(),
                    group.history.to_numpy(),
                    y.to_numpy(dtype=float, na_value=np.nan),
                    k,
                ),
            )
        )
    fields = pd.DataFrame(rows)
    means = fields.groupby("well")[["lower", "upper", "expected"]].mean().mean()
    summary = pd.DataFrame(
        [
            dict(
                issued=len(cases),
                measured=int(fields.measured.sum()),
                assumed_extra_positive=int(fields.assumed_extra_positive.sum()),
                well_fallback_cells=int(fields.loc[fields.well_fallback, "issued"].sum()),
                wells=len(wells),
                fields=len(fields),
                **means.to_dict(),
            )
        ]
    )
    return fields, summary


def audit(cases):
    summary, bounds = [], []
    for name in CASES:
        labels = cases[KEY].assign(annexin_positive=cases[name])
        summary.append(evaluate(cases, labels).assign(endpoint=name))
        bounds.append(endpoint_bounds(cases, labels).assign(endpoint=name, scope="all_issued"))
        if name == "official":
            subset = cases[cases.registered]
            bounds.append(endpoint_bounds(subset, labels).assign(endpoint=name, scope="registered_fields"))
    official = cases.assign(annexin_positive=cases.official)
    limits = brier_contributions(official)
    cases = cases.assign(width=limits.upper - limits.lower)
    for col in ["geometry_match", "same_id_match"]:
        cases[col] = cases[col].astype("boolean").fillna(False).astype(int)
    coverage = cases.groupby(["dose_nM", "well", "field", "reason"], as_index=False).agg(
        cells=("track", "size"),
        mask_measured=("mask_expansion", "count"),
        mask_positive=("mask_expansion", "sum"),
        geometry_matches=("geometry_match", "sum"),
        same_id_matches=("same_id_match", "sum"),
        bound_width=("width", "sum"),
    )
    measured = pd.concat(summary, ignore_index=True).drop(columns="opening_cohort")
    prior = pd.read_csv(TABLE / "annexin_reference_replay.csv").set_index("metric").sort_index()
    current = measured.query("endpoint=='official'").set_index("metric").sort_index()
    for col in [
        "issued",
        "measured",
        "positive",
        "fields",
        "wells",
        "opening",
        "history",
        "ci_low",
        "ci_high",
    ]:
        np.testing.assert_allclose(current[col], prior[col], atol=1e-12, rtol=0)
    prevalence_fields, prevalence = prevalence_sensitivity(cases)
    return dict(
        coverage=coverage,
        bounds=pd.concat(bounds, ignore_index=True),
        measured=measured,
        prevalence_fields=prevalence_fields,
        prevalence=prevalence,
    )


def main():
    for name, result in audit(load_cases()).items():
        result.to_csv(TABLE / ("endpoint_" + name + ".csv"), index=False)


if __name__ == "__main__":
    main()
