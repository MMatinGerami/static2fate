"""Cell-level, one-shot warnings of a first measured nuclear-threshold crossing."""

import numpy as np

from .forecast import crossing, history_features, risk_set

HORIZON = 2  # 30-minute frames
MODELS = ("extrapolation", "two_markers", "all_measurements", "original_history")


def observation_masks(hand):
    """Distinguish when an alert can be sent from when a historical training window is complete."""
    visible, present, onset = crossing(hand)
    n_times = hand.shape[1] - HORIZON
    observed = present[:, :n_times] & present[:, :1] & ~np.logical_or.accumulate(visible, axis=1)[:, :n_times]
    complete = np.column_stack([risk_set(hand, f, HORIZON)[0] for f in range(n_times)])
    followup = present[:, 1 : n_times + 1] & present[:, 2 : n_times + 2]
    lead = onset[:, None] - np.arange(n_times)
    positive = (onset[:, None] < hand.shape[1]) & (lead > 0) & (lead <= HORIZON)
    return observed, complete, followup, positive, onset


def coverage_reason(present, observed, complete, followup, positive, onset):
    """Classify each crossing by the first completeness requirement that could be relaxed."""
    candidate = observed & positive
    prefix_ok = np.logical_and.accumulate(present, axis=1)[:, : observed.shape[1]]
    return np.select(
        [
            onset == present.shape[1],
            (complete & positive).any(1),
            ~candidate.any(1),
            (candidate & followup).any(1),
            (candidate & prefix_ok).any(1),
        ],
        ["no_crossing", "originally_covered", "no_observed_cutoff", "earlier_gap", "incomplete_followup"],
        default="earlier_and_followup_gaps",
    )


def feature_panel(hand, dose):
    """Projected signed margins use only the last two available measurements and elapsed time.

    Both signed margins are positive at crossing. For each of the next two frames take the
    weaker projected margin, then use the larger of those two scores as the simple warning.
    """
    n, t = hand.shape[:2]
    markers = hand[:, :, [0, 3]].astype(float)
    if np.any(markers[np.isfinite(markers)] <= 0):
        raise ValueError("positive nuclear area and Hoechst are required for log-ratios")
    margins = np.log2(markers / markers[:, :1]) * np.array([-1.0, 1.0]) - 1
    last = np.zeros(n, dtype=int)
    cells = np.arange(n)
    panel = {model: [] for model in MODELS}
    for f in range(t - HORIZON):
        current = margins[:, f]
        slope = (current - margins[cells, last]) / np.maximum(f - last, 1)[:, None]
        projected = np.maximum((current + slope).min(1), (current + 2 * slope).min(1))
        shared = np.column_stack([np.log1p(dose), np.full(n, f), np.full(n, f * f)])
        bio = np.column_stack([shared, current, slope, current.min(1), projected])
        history = history_features(hand, f)
        marker_cols = [offset + c for offset in range(0, history.shape[1], hand.shape[2]) for c in [0, 3]]
        panel["extrapolation"].append(projected[:, None])
        panel["two_markers"].append(np.c_[bio, history[:, marker_cols]])
        panel["all_measurements"].append(np.c_[bio, history])
        panel["original_history"].append(np.c_[shared, history])
        last = np.where(np.isfinite(current).all(1), f, last)
    return {k: np.stack(v, axis=1) for k, v in panel.items()}


def first_alert(scores, threshold):
    """Scores at unavailable cutoffs must be NaN."""
    fired = np.isfinite(scores) & (scores >= threshold)
    return np.where(fired.any(1), fired.argmax(1), -1)


def outcomes(first, onset, followup):
    issued = first >= 0
    lead = onset - first
    event = onset < followup.shape[1] + HORIZON
    timely = issued & event & (lead >= 1) & (lead <= HORIZON)
    verified = followup[np.arange(len(first)), first.clip(min=0)]
    return np.select(
        [~issued, timely & (lead == 1), timely, verified],
        ["no_alert", "30_min", "60_min", "false"],
        default="unverifiable",
    )


def choose_threshold(scores, onset, followup, budget_per_100=5):
    """Maximise timely first alerts subject to a conservative burden on inner validation rows."""
    finite = scores[np.isfinite(scores)]
    candidates = np.unique(np.quantile(finite, np.linspace(0, 1, 401)))
    best = (0, 0, np.inf)
    for threshold in candidates:
        outcome = outcomes(first_alert(scores, threshold), onset, followup)
        cost = np.isin(outcome, ["false", "unverifiable"]).sum()
        if 100 * cost > budget_per_100 * len(scores):
            continue
        hits = np.isin(outcome, ["30_min", "60_min"]).sum()
        best = max(best, (int(hits), -int(cost), float(threshold)))
    return best[2]
