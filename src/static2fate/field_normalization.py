"""Research forecasts from within-image fluorescence ranks and field-wide probability offsets."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from .plate_validation import KEY
from .timing import MODEL

FIELD_MODELS = {
    "field_opening": MODEL.with_name("vicar_field_nuclear_opening_v1.json"),
    "field_update": MODEL.with_name("vicar_field_nuclear_2h_v1.json"),
}


def clipped_logits(scores):
    p = np.asarray(scores, float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("expected finite probabilities between zero and one")
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def offset_for_mean(scores, target):
    logits = clipped_logits(scores)
    if not logits.size or not 0 < target < 1:
        raise ValueError(
            "a finite intercept requires observations and a target strictly between zero and one"
        )
    # Center the bracket at the requested log odds, including for nearly saturated field means.
    center = logit(target)
    return brentq(
        lambda b: expit(logits + b).mean() - target, center - logits.max() - 1, center - logits.min() + 1
    )


def preserve_opening_mean(issued):
    if issued.duplicated(KEY).any() or issued[KEY].isna().any().any():
        raise ValueError("expected a single opening prediction per identified nucleus")
    clipped_logits(issued.opening)
    out = issued.copy().reset_index(drop=True)
    out["opening_field_mean"] = np.nan
    out["mean_preserved_update"] = np.nan
    for _, g in out.loc[out.field_update.notna()].groupby(KEY[:-1]):
        target = float(g.opening.to_numpy(dtype=float).mean())
        z = clipped_logits(g.field_update)
        new = target if target in (0.0, 1.0) else expit(z + offset_for_mean(g.field_update, target))
        out.loc[g.index, "opening_field_mean"] = target
        out.loc[g.index, "mean_preserved_update"] = new
    out["mean_preserved_fallback"] = out.mean_preserved_update.fillna(out.opening)
    return out
