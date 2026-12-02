import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from static2fate.forecast import crossing
from static2fate.warnings import (
    choose_threshold,
    coverage_reason,
    feature_panel,
    first_alert,
    observation_masks,
    outcomes,
)


def test_tracking_gap_audit_and_decisions_at_observation_time():
    hand = np.ones((6, 7, 4))
    hand[:5, 5, 0] = 0.4
    hand[:5, 5, 3] = 2.2
    for cell, gaps in enumerate([[], [1], [4], [1, 4], [3, 4], []]):
        hand[cell, gaps, :] = np.nan
    observed, complete, followup, pos, onset = observation_masks(hand)
    present = crossing(hand)[1]
    reasons = coverage_reason(present, observed, complete, followup, pos, onset)
    assert reasons.tolist() == [
        "originally_covered",
        "earlier_gap",
        "incomplete_followup",
        "earlier_and_followup_gaps",
        "no_observed_cutoff",
        "no_crossing",
    ]
    assert np.all(observed[:, 0])
    assert observed[1, 3] and not complete[1, 3]
    assert observed[2, 3] and not followup[2, 3]
    # The unseen next frame can alter completeness, never whether to issue a score now.
    hand[2, 4, :] = 1
    updated = observation_masks(hand)
    np.testing.assert_array_equal(updated[0][:, :4], observed[:, :4])


def test_extrapolation_uses_elapsed_time_and_never_uses_future_frames():
    hand = np.ones((1, 6, 4))
    hand[:, 1, :] = np.nan
    hand[:, 2, 0] = 2**-0.5
    hand[:, 2, 3] = 2**0.5
    panel = feature_panel(hand, np.array([4.88]))
    # Halfway to both thresholds after two frames; extrapolation reaches them two frames later.
    np.testing.assert_allclose(panel["extrapolation"][0, 2, 0], 0, atol=1e-12)
    hand[:, 3:] = 900
    changed = feature_panel(hand, np.array([4.88]))
    for method in panel:
        np.testing.assert_allclose(changed[method][:, :3], panel[method][:, :3], equal_nan=True)


def test_first_alert_counts_and_unknown_followup():
    risk = np.array(
        [
            [0.9, 0.95, 0.1],
            [0.1, 0.9, 0.95],
            [0.1, 0.9, 0.95],
            [0.1, np.nan, 0.2],
            [0.1, 0.9, 0.1],
            [0.9, 0.9, 0.1],
        ]
    )
    first = first_alert(risk, 0.8)
    np.testing.assert_array_equal(first, [0, 1, 1, -1, 1, 0])
    follow = np.ones_like(risk, dtype=bool)
    follow[2, 1] = follow[4, 1] = False
    # A measured positive at +60 min establishes a hit even if the intermediate image is absent.
    assert outcomes(first, np.array([1, 4, 3, 5, 5, 4]), follow).tolist() == [
        "30_min",
        "false",
        "60_min",
        "no_alert",
        "unverifiable",
        "false",
    ]


def test_threshold_budget_charges_unverifiable_alerts():
    risk = np.array([[0.7], [0.9]])
    onset = np.array([1, 3])
    follow = np.array([[True], [False]])
    threshold = choose_threshold(risk, onset, follow, budget_per_100=0)
    assert np.isinf(threshold)
    assert (first_alert(risk, threshold) == -1).all()


def test_outer_outcomes_cannot_change_training_threshold_or_probabilities(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    run = importlib.import_module("54_alert_replay")
    monkeypatch.setattr(run, "MODELS", ["two_markers"])
    rng = np.random.default_rng(42)
    rows = np.repeat(list("CDE"), 12)
    h = rng.uniform(0.9, 1.1, (len(rows), 7, 4))
    h[::2, 4, 0] = 0.3
    h[::2, 4, 3] = 3
    d = {
        "track": np.array([f"{r}-01_F0001_{i}" for i, r in enumerate(rows)]),
        "hand": h,
        "dose": np.full(len(rows), 19.53),
    }
    obs, complete, follow, y, onset = observation_masks(h)
    _, w1, t1 = run.evaluate_folds(d, obs, complete, follow, y, onset)
    y[rows == "E"] = ~y[rows == "E"]
    onset[rows == "E"] = h.shape[1]
    _, w2, t2 = run.evaluate_folds(d, obs, complete, follow, y, onset)
    pd.testing.assert_frame_equal(t1[t1.held == "E"], t2[t2.held == "E"])
    te = w1.track.str.startswith("E")
    np.testing.assert_array_equal(w1.loc[te, "score"], w2.loc[te, "score"])
