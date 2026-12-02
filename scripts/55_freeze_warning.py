"""Fit and lock one two-marker model using only the original development cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from static2fate.forecast import DATA, linear_model
from static2fate.plate_validation import SCHEMAS, MODEL, RELATIVE_MODEL, model_features, score_tracks
from static2fate.warnings import observation_masks, choose_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--relative", action="store_true", help="fit the prespecified gain-invariant comparator")
    args = parser.parse_args()
    with np.load(DATA / "cohort.npz") as data:
        if data["columns"][[0, 3]].tolist() != ["area", "hoechst_nuc_mean"]:
            raise ValueError("unexpected marker order")
        hand, dose, tracks = data["hand"], data["dose"], data["track"]
    observed, complete, followup, positive, onset = observation_masks(hand)
    markers = hand[:, :, [0, 3]]
    schema = "static2fate.relative_markers.v1" if args.relative else "static2fate.two_marker.v1"
    dest = args.out or (RELATIVE_MODEL if args.relative else MODEL)
    x = model_features(markers, dose, schema)
    row = np.array([s[0] for s in tracks])
    if set(row) != {"C", "D", "E"}:
        raise ValueError("expected three development rows")
    oof = np.full(observed.shape, np.nan)
    for held in "CDE":
        train = complete & (row != held)[:, None]
        test = observed & (row == held)[:, None]
        clf = linear_model(x[train], positive[train])
        oof[test] = clf.predict_proba(x[test])[:, 1]
    threshold = choose_threshold(oof, onset, followup, budget_per_100=5)
    clf = linear_model(x[complete], positive[complete])
    imp, std, reg = clf.named_steps.values()
    digest = hashlib.sha256()
    for component in [tracks.astype("U"), dose, markers]:
        digest.update(np.ascontiguousarray(component).tobytes())
    model = dict(
        schema=schema,
        feature_names=SCHEMAS[schema],
        source="S-BIAD2515",
        cohort_sha256=digest.hexdigest(),
        training_tracks=len(tracks),
        training_windows=int(complete.sum()),
        training_dose_range_nM=[float(dose.min()), float(dose.max())],
        cutoff_minutes=list(range(0, 301, 30)),
        horizon_minutes=60,
        threshold=float(threshold),
        impute=imp.statistics_.tolist(),
        mean=std.mean_.tolist(),
        scale=std.scale_.tolist(),
        coef=reg.coef_[0].tolist(),
        intercept=float(reg.intercept_[0]),
    )
    score, _, _ = score_tracks(markers, dose, model)
    np.testing.assert_allclose(score[observed], clf.predict_proba(x[observed])[:, 1], rtol=1e-12, atol=1e-12)
    payload = json.dumps(model, sort_keys=True, indent=2, allow_nan=False) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_text() != payload:
        raise ValueError("existing locked artifact differs; use --out for a new candidate")
    if not dest.exists():
        with dest.open("x") as f:
            f.write(payload)
    print(
        f"{len(tracks)} cells, {int(complete.sum())} windows; threshold {threshold:.8f}; "
        f"sha256 {hashlib.sha256(payload.encode()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
