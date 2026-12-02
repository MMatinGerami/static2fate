"""Prediction from an observed cell trajectory. Frame indices here start at zero."""

import os
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("STATIC2FATE_DATA", ROOT / "data/processed")) / "observed"
OUT = ROOT / "results/observed"


def linear_model(features, target):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=1000),
    ).fit(features, target)


def fit_field_ranker(x, labels, fields):
    """Equal total training weight per mixed-class field; feature scaling uses only training cells."""
    scaler = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    z = scaler.fit_transform(x)
    examples, weights = [], []
    for name in np.unique(fields):
        idx = np.flatnonzero(fields == name)
        pos = idx[labels[idx]]
        neg = idx[~labels[idx]]
        if pos.size and neg.size:
            diffs = (z[pos, None, :] - z[neg][None, :, :]).reshape(-1, z.shape[1])
            examples.append(diffs)
            weights.append(np.full(len(diffs), 1 / len(diffs)))
    if not examples:
        raise ValueError("no mixed-class fields for pairwise training")
    xpair = np.concatenate(examples)
    weight = np.concatenate(weights) * len(x) / (2 * len(examples))
    reg = LogisticRegression(C=0.1, max_iter=1000, fit_intercept=False)
    reg.fit(np.vstack([xpair, -xpair]), np.repeat([1, 0], len(xpair)), sample_weight=np.tile(weight, 2))
    return make_pipeline(*scaler.named_steps.values(), reg)


def history_features(hand, frame, history=True):
    """Last available measurement and its differences from baseline and the preceding observation."""
    x = np.log1p(np.maximum(hand[:, : frame + 1], 0))
    return transformed_history(x, history)


def transformed_history(x, history=True):
    """Extract current values and changes from a transformed observation prefix with past-only filling."""
    indices = np.arange(x.shape[1])[None, :, None]
    last = np.maximum.accumulate(np.where(np.isfinite(x), indices, 0), axis=1)
    filled = np.take_along_axis(x, last, axis=1)
    current = filled[:, -1]
    if not history:
        return current
    return np.concatenate([current, current - filled[:, 0], current - filled[:, max(x.shape[1] - 2, 0)]], axis=1)


def crossing(hand):
    """First measured crossing of the nuclear rule, including transient crossings."""
    area, hoechst = hand[:, :, 0], hand[:, :, 3]
    present = np.isfinite(area) & np.isfinite(hoechst)
    visible = (area < 0.5 * area[:, :1]) & (hoechst > 2 * hoechst[:, :1]) & present
    onset = np.where(visible.any(1), visible.argmax(1), hand.shape[1])
    return visible, present, onset


def risk_set(hand, frame, horizon=2):
    if frame < 0 or frame + horizon >= hand.shape[1] or horizon <= 0:
        raise ValueError("the complete prospective window must be inside the movie")
    _, present, onset = crossing(hand)
    eligible = present[:, : frame + horizon + 1].all(1) & (onset > frame)
    return eligible, onset <= frame + horizon


def scores(y, p):
    mixed = len(np.unique(y)) == 2
    return dict(
        n=len(y),
        events=int(y.sum()),
        auroc=roc_auc_score(y, p) if mixed else np.nan,
        average_precision=average_precision_score(y, p) if y.any() else np.nan,
        brier=np.mean((p - y) ** 2),
        predicted=p.mean(),
        observed=y.mean(),
    )
