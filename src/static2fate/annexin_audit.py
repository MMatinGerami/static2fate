"""Paired, field- and well-aware evaluation of terminal Annexin V probabilities."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .annexin import HEADS, WITHHELD, reference_model
from .plate_validation import KEY


def field_metrics(y, scores):
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores)
    if scores.ndim != 2 or len(scores) != len(y) or not np.isfinite(scores).all():
        raise ValueError("one finite probability per case and method is required")
    auc = np.full(scores.shape[1], np.nan)
    positives = int(y.sum())
    if 0 < positives < len(y):
        ranks = rankdata(scores, axis=0, method="average")
        auc = (ranks[y].sum(axis=0) - positives * (positives + 1) / 2) / (positives * (len(y) - positives))
    return auc, ((scores - y[:, None]) ** 2).mean(axis=0)


def paired_effect(wide, a, b, primary):
    df = wide[[a, b]].dropna()
    delta = df[a] - df[b]
    if not len(delta):
        return dict(wells=0, estimate=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)
    rng = np.random.default_rng(42)
    total = np.zeros(2000)
    for _, g in delta.groupby(level="dose_nM"):
        x = g.to_numpy()
        total += x[rng.integers(len(x), size=(len(total), len(x)))].sum(axis=1)
    lo, hi = np.percentile(total / len(delta), [2.5, 97.5])
    p = np.nan
    if primary:
        if len(delta) != 15:
            raise ValueError("primary comparison requires all fifteen wells")
        signs = np.asarray(list(product([-1, 1], repeat=len(delta))), dtype=np.int8)
        p = np.mean(np.abs(signs @ delta.to_numpy()) >= abs(delta.sum()) - 1e-12)
    return dict(wells=len(df), estimate=delta.mean(), ci_low=lo, ci_high=hi, p=p)


def join_endpoints(issued, labels):
    """Validate locked scores and attach endpoint calls while preserving every opening track."""
    if issued.empty:
        raise ValueError("no opening cohort to evaluate")
    for frame in [issued, labels]:
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("expected unique, identified tracks")
    if not issued.model_sha256.isin([reference_model()[1]]).all():
        raise ValueError("scores must use the frozen Annexin V reference")
    if not issued.status.isin(("issued", *WITHHELD)).all():
        raise ValueError("unrecognized eligibility status")
    doses = issued.dose_nM.to_numpy(dtype=float)
    if (
        not np.isfinite(doses).all()
        or (doses < 0).any()
        or issued.groupby(KEY[:2]).dose_nM.nunique().gt(1).any()
    ):
        raise ValueError("each well needs one finite nonnegative dose")
    active = issued.status.eq("issued")
    p = issued.loc[active, list(HEADS)].to_numpy(dtype=float)
    if (
        not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or issued.loc[~active, list(HEADS)].notna().any().any()
    ):
        raise ValueError("invalid probabilities or eligibility in saved scores")
    if not labels.annexin_positive.dropna().isin([True, False]).all():
        raise ValueError("use binary 1/0 endpoint calls or missing values")
    both = issued.merge(labels[KEY + ["annexin_positive"]], on=KEY, how="left", validate="one_to_one")
    if (
        not labels.empty
        and not pd.MultiIndex.from_frame(issued[KEY]).isin(pd.MultiIndex.from_frame(labels[KEY])).any()
    ):
        raise ValueError("no endpoint track IDs match the opening cohort")
    both["cohort"] = np.where(both.dose_nM.eq(0), "vehicle", "treated")
    return both


def brier_contributions(cases):
    """Weighted per-recipient limits for one plate and dose cohort of validated, issued scores."""
    y = cases.annexin_positive.to_numpy(dtype=float, na_value=np.nan)
    opening, history = cases.opening.to_numpy(), cases.history.to_numpy()
    d0 = (history - opening) * (history + opening)
    d1 = (history - opening) * (history + opening - 2)
    observed = np.where(y == 1, d1, d0)
    missing = np.isnan(y)
    cells = cases.groupby(["well", "field"]).track.transform("size")
    fields = cases.groupby("well").field.transform("nunique")
    weight = 1.0 / (cells * fields * cases.well.nunique())
    return pd.DataFrame(
        dict(
            lower=weight * np.where(missing, np.minimum(d0, d1), observed),
            upper=weight * np.where(missing, np.maximum(d0, d1), observed),
        ),
        index=cases.index,
    )


def endpoint_bounds(issued, labels):
    """Sharp limits on the Brier difference (history minus opening) among all issued tracks."""
    rows = []
    both = join_endpoints(issued, labels)
    for (plate, cohort), part in both.groupby(["plate", "cohort"]):
        cases = part.loc[part.status.eq("issued")]
        limits = brier_contributions(cases).sum(min_count=1)
        rows.append(
            dict(
                plate=plate,
                cohort=cohort,
                issued=len(cases),
                measured=cases.annexin_positive.count(),
                wells=cases.well.nunique(),
                fields=len(cases[["well", "field"]].drop_duplicates()),
                lower=limits.lower,
                upper=limits.upper,
                width=limits.upper - limits.lower,
            )
        )
    return pd.DataFrame(rows)


def evaluate(issued, labels):
    both = join_endpoints(issued, labels)
    rows = []
    for (plate, cohort), part in both.groupby(["plate", "cohort"]):
        eligible = part[part.status.eq("issued")]
        cases = eligible.dropna(subset="annexin_positive")
        details = []
        for (dose, well, field), g in cases.groupby(["dose_nM", "well", "field"]):
            auroc, brier = field_metrics(g.annexin_positive, g[list(HEADS)].to_numpy())
            for i, head in enumerate(HEADS):
                details.append(
                    dict(
                        dose_nM=dose,
                        well=well,
                        field=field,
                        head=head,
                        auroc=auroc[i],
                        brier=brier[i],
                        n=len(g),
                    )
                )
        fields = pd.DataFrame(details, columns=["dose_nM", "well", "field", "head", "auroc", "brier", "n"])
        wells = fields.groupby(["dose_nM", "well", "head"])[["auroc", "brier"]].mean().reset_index()
        for metric in ["auroc", "brier"]:
            wide = (
                wells.pivot(index=["dose_nM", "well"], columns="head", values=metric)
                .reindex(columns=list(HEADS))
                .dropna()
            )
            # External plates can have different numbers of replicates and doses.
            effect = paired_effect(wide, "history", "opening", primary=False)
            replicates = wide.groupby(level="dose_nM").size()
            has_replication = len(replicates) > 0 and replicates.ge(2).all()
            df = fields[fields["head"].eq("history") & fields[metric].notna()]
            rows.append(
                dict(
                    plate=plate,
                    cohort=cohort,
                    metric=metric,
                    opening_cohort=len(part),
                    issued=len(eligible),
                    measured=len(cases),
                    positive=int(cases.annexin_positive.sum()),
                    metric_cases=int(df.n.sum()),
                    fields=len(df),
                    wells=len(wide),
                    opening=wide.opening.mean(),
                    history=wide.history.mean(),
                    delta=effect["estimate"],
                    ci_low=effect["ci_low"] if has_replication else np.nan,
                    ci_high=effect["ci_high"] if has_replication else np.nan,
                )
            )
    return pd.DataFrame(rows)
