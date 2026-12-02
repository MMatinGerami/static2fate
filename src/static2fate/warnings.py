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


def _marker_prefixes(markers, dose):
    """Signed distances from both thresholds and their elapsed-time-corrected slopes."""
    n, t = markers.shape[:2]
    values = markers.astype(float)
    if np.any(values[np.isfinite(values)] <= 0):
        raise ValueError("positive nuclear area and Hoechst are required for log-ratios")
    margins = np.log2(values / values[:, :1]) * np.array([-1.0, 1.0]) - 1
    last = np.zeros(n, dtype=int)
    cells = np.arange(n)
    for f in range(t - HORIZON):
        current = margins[:, f]
        slope = (current - margins[cells, last]) / np.maximum(f - last, 1)[:, None]
        projected = np.maximum((current + slope).min(1), (current + 2 * slope).min(1))
        shared = np.column_stack([np.log1p(dose), np.full(n, f), np.full(n, f * f)])
        bio = np.column_stack([shared, current, slope, current.min(1), projected])
        yield f, shared, bio, projected
        last = np.where(np.isfinite(current).all(1), f, last)


def two_marker_features(markers, dose):
    """Two-marker model inputs from area and raw nuclear Hoechst in that order."""
    return np.stack(
        [np.c_[bio, history_features(markers, f)] for f, _, bio, _ in _marker_prefixes(markers, dose)], axis=1
    )


def feature_panel(hand, dose):
    markers = hand[:, :, [0, 3]]
    panel = {model: [] for model in MODELS}
    for f, shared, bio, projected in _marker_prefixes(markers, dose):
        history = history_features(hand, f)
        panel["extrapolation"].append(projected[:, None])
        panel["two_markers"].append(np.c_[bio, history_features(markers, f)])
        panel["all_measurements"].append(np.c_[bio, history])
        panel["original_history"].append(np.c_[shared, history])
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


def choose_threshold(scores, onset, followup, budget_per_100=5, minimum=None):
    """Maximise timely first alerts subject to a conservative burden on inner validation rows."""
    finite = scores[np.isfinite(scores)]
    candidates = np.unique(np.quantile(finite, np.linspace(0, 1, 401)))
    if minimum is not None:
        candidates = np.unique(np.r_[minimum, candidates[candidates >= minimum]])
    best = (0, 0, np.inf)
    for threshold in candidates:
        outcome = outcomes(first_alert(scores, threshold), onset, followup)
        cost = np.isin(outcome, ["false", "unverifiable"]).sum()
        if 100 * cost > budget_per_100 * len(scores):
            continue
        hits = np.isin(outcome, ["30_min", "60_min"]).sum()
        best = max(best, (int(hits), -int(cost), float(threshold)))
    return best[2]
