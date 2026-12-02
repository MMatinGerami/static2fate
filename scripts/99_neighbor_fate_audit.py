"""Audit issued Annexin V forecasts on held-out wells and shuffle neighbor locations within field."""

import importlib

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import false_discovery_control

from static2fate.annexin_audit import field_metrics, paired_effect
from static2fate.forecast import DATA, ROOT

study = importlib.import_module("98_neighbor_fate")
TABLE = ROOT / "results/tables"


def shuffled_scores(issued, n=199):
    """Shuffle the joint neighbor contribution, holding each cell's own dose, history and motion fixed."""
    rng = np.random.default_rng(42)
    strata = ["plate", "well", "field", "own_previous"]
    if issued[strata].isna().any().any():
        raise ValueError("all forecasts need a shuffle stratum")
    peers = issued.neighbor_logit.to_numpy()
    assignments = np.empty((len(issued), n))
    for _, idx in issued.groupby(strata, sort=True).indices.items():
        for j in range(n):
            assignments[idx, j] = rng.permutation(peers[idx])
    return expit(issued.own_logit.to_numpy()[:, None] + assignments)


def audit(issued, shuffled, labels):
    known = issued.track.map(labels)
    measured = known.notna().to_numpy()
    y = known.eq(True).to_numpy(dtype=bool)
    scores = np.column_stack([issued[study.NAMES].to_numpy(), shuffled])
    tags = ["dose_nM", "well", "field"]
    fields, controls, counts = [], [], []
    for key, idx in issued.groupby(tags, sort=True).indices.items():
        tag = dict(zip(tags, key, strict=True))
        counts.append(
            dict(
                **tag,
                eligible=len(idx),
                measured=measured[idx].sum(),
                positive=y[idx].sum(),
                eligible_with_neighbor=issued.has_neighbors.iloc[idx].sum(),
                eligible_linked=issued.linked_neighbors.iloc[idx].sum(),
                measured_linked=(issued.linked_neighbors.iloc[idx].to_numpy() & measured[idx]).sum(),
            )
        )
        valid = idx[measured[idx]]
        for cohort, ix in [("all", valid), ("linked", valid[issued.linked_neighbors.iloc[valid].to_numpy()])]:
            if not len(ix):
                continue
            auc, brier = field_metrics(
                y[ix], scores[ix, :] if cohort == "all" else scores[ix, : len(study.NAMES)]
            )
            for j, name in enumerate(study.NAMES):
                fields.append(
                    dict(
                        **tag,
                        cohort=cohort,
                        method=name,
                        cells=len(ix),
                        positive=y[ix].sum(),
                        auroc=auc[j],
                        brier=brier[j],
                    )
                )
            if cohort == "all":
                n = len(study.NAMES)
                controls.append(
                    pd.DataFrame(dict(**tag, draw=np.arange(len(auc) - n), auroc=auc[n:], brier=brier[n:]))
                )
    fields = pd.DataFrame(fields)
    counts = pd.DataFrame(counts)
    # Check that the reference and the recipients reproduce the previous endpoint benchmark field by field.
    previous = pd.read_csv(TABLE / "locked_warning_annexin_fields.csv").query("dose_nM>0 and measured>0")
    ours = fields.query("cohort=='all' and method=='history'").merge(
        previous, on=tags, how="outer", validate="one_to_one", indicator=True
    )
    if not ours["_merge"].eq("both").all() or not (ours.cells == ours.measured).all():
        raise ValueError("the original endpoint recipients did not reproduce")
    np.testing.assert_array_equal(ours.positive_x, ours.positive_y)
    np.testing.assert_allclose(ours.auroc, ours.annexin_history_auroc, atol=1e-12, rtol=0, equal_nan=True)
    wells = fields.groupby(["cohort", "method", "dose_nM", "well"], as_index=False).agg(
        cells=("cells", "sum"),
        fields=("field", "size"),
        mixed_fields=("auroc", "count"),
        auroc=("auroc", "mean"),
        brier=("brier", "mean"),
    )
    estimates = wells.groupby(["cohort", "method"], as_index=False).agg(
        cells=("cells", "sum"),
        fields=("fields", "sum"),
        mixed_fields=("mixed_fields", "sum"),
        wells=("well", "size"),
        ranking_wells=("auroc", "count"),
        auroc=("auroc", "mean"),
        brier=("brier", "mean"),
    )
    rows = []
    for cohort, sub in wells.groupby("cohort"):
        for metric in ["auroc", "brier"]:
            wide = sub.pivot(index=["dose_nM", "well"], columns="method", values=metric)
            for a, b in [
                ("neighbor_motion", "history"),
                ("neighbor_motion", "local_context"),
                ("neighbor_motion", "own_motion"),
                ("local_context", "own_motion"),
                ("own_motion", "history"),
            ]:
                primary = cohort == "all" and a == "neighbor_motion" and b in ["history", "local_context"]
                rows.append(
                    dict(
                        cohort=cohort,
                        metric=metric,
                        a=a,
                        b=b,
                        primary=primary,
                        **paired_effect(wide, a, b, primary),
                    )
                )
    effects = pd.DataFrame(rows)
    primary = effects.primary
    if primary.sum() != 4:
        raise ValueError("expected four primary comparisons")
    effects.loc[primary, "q_by"] = false_discovery_control(effects.loc[primary, "p"], method="by")
    control = pd.concat(controls).groupby(["draw", "well"])[["auroc", "brier"]].mean().groupby("draw").mean()
    return dict(
        fields=fields, coverage=counts, summary=estimates, effects=effects, shuffles=control.reset_index()
    )


def main():
    issued = pd.read_parquet(study.WORK / "issued.parquet")
    if len(issued) != 8300 or issued.track.duplicated().any() or issued.well.nunique() != 15:
        raise ValueError("unexpected held-out set")
    shuffled = shuffled_scores(issued)
    labels = (
        pd.read_parquet(DATA.parent / "fate_labels.parquet", columns=["track", "annexin_positive"])
        .set_index("track")
        .annexin_positive
    )
    for name, data in audit(issued, shuffled, labels).items():
        data.to_csv(TABLE / ("neighbor_fate_" + name + ".csv"), index=False)


if __name__ == "__main__":
    main()
