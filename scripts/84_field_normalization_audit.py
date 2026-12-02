"""Evaluate frozen field-relative forecasts and simulate calibration from two disjoint labelled fields."""

import importlib
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import false_discovery_control

from static2fate.field_normalization import clipped_logits, offset_for_mean
from static2fate.forecast import ROOT
from static2fate.plate_validation import KEY

study = importlib.import_module("83_field_normalization")
metrics = importlib.import_module("69_timing_replay")
sign_flip = importlib.import_module("75_reporter_multiplicity").signed_field_test
TABLE = ROOT / "results/tables"
HEADS = ["opening", "updated", "field_opening", "field_update"]


def load_cases(condition):
    if condition == "st":
        cohort = pd.read_parquet(study.WORK / "st_held_line.parquet")
        cohort["prior"] = cohort.line.map(
            {line: cohort.loc[~cohort.line.eq(line), "by_12h"].mean() for line in cohort.line.unique()}
        )
        return cohort[cohort.death_minute.ge(240)].copy()
    file = "audited_phase.parquet" if condition == "bp" else "audited.parquet"
    known = pd.read_parquet(study.replay.WORK / condition / file).query("cadence==30")
    issued = pd.read_parquet(study.WORK / (condition + "_issued.parquet"))
    cols = KEY + ["line", "by_12h", "death_minute", "lead_2h", "issued_update"]
    frame = issued.merge(known[cols], on=KEY, validate="one_to_one", how="outer", indicator=True)
    if not frame["_merge"].eq("both").all() or not frame.issued_update.equals(frame.field_update.notna()):
        raise ValueError("the blind replay and annotations have different recipients")
    st = pd.read_parquet(study.WORK / "st_held_line.parquet", columns=["by_12h"])
    return frame[frame.issued_update & frame.lead_2h].copy().assign(prior=st.by_12h.mean())


def summarize_cases(frame, methods):
    fields = pd.concat([metrics.field_metrics(frame, m).assign(method=m) for m in methods], ignore_index=True)
    fields["observed"] = fields.early / fields.cells
    by_line = fields.groupby(["line", "method"], as_index=False).agg(
        cells=("cells", "sum"),
        early=("early", "sum"),
        fields=("field", "size"),
        mixed_fields=("auroc", "count"),
        auroc=("auroc", "mean"),
        brier=("brier", "mean"),
        observed=("observed", "mean"),
        predicted=("score_mean", "mean"),
    )
    macro = by_line.groupby("method", as_index=False).agg(
        cells=("cells", "sum"),
        early=("early", "sum"),
        fields=("fields", "sum"),
        mixed_fields=("mixed_fields", "sum"),
        auroc=("auroc", "mean"),
        brier=("brier", "mean"),
        observed=("observed", "mean"),
        predicted=("predicted", "mean"),
    )
    for m in methods:
        lines = by_line[by_line.method.eq(m)]
        if len(lines) != 3:
            macro.loc[macro.method.eq(m), ["auroc", "brier", "observed", "predicted"]] = np.nan
        elif lines.auroc.isna().any():
            macro.loc[macro.method.eq(m), "auroc"] = np.nan
    return fields, pd.concat([by_line, macro.assign(line="equal_line_mean")], ignore_index=True)


def fit_offset(scores, y):
    """Fit a single odds multiplier to the smoothed calibration-field prevalence."""
    p = np.asarray(scores, float)
    y = np.asarray(y)
    if (
        not len(p)
        or p.shape != y.shape
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("expected finite probabilities and matching binary calibration outcomes")
    prior = (y.sum() + 0.5) / (len(y) + 1.0)
    return prior, offset_for_mean(p, prior)


def local_predictions(cases, field_pair):
    sites = cases.field.str.rsplit("_", n=1).str[-1].astype(int)
    cal = cases[sites.isin(field_pair)]
    test = cases[~sites.isin(field_pair)].copy()
    rows = []
    for line, held in test.groupby("line"):
        train = cal[cal.line.eq(line)]
        fallback = held.prior.iloc[0]
        if set(held.field) & set(train.field):
            raise ValueError("calibration and evaluation overlap")
        for method in HEADS:
            if train.empty:
                prior, offset = fallback, 0.0
                corrected = held[method]
            else:
                prior, offset = fit_offset(train[method], train.by_12h)
                corrected = expit(clipped_logits(held[method]) + offset)
            test.loc[held.index, "local_prior"] = prior
            test.loc[held.index, "cal_" + method] = corrected
            rows.append(
                dict(
                    line=line,
                    method=method,
                    calibration_cases=len(train),
                    early=train.by_12h.sum(),
                    prior=prior,
                    offset=offset,
                    test_cases=len(held),
                )
            )
    return test, rows


def run():
    summaries, field_tables, effects, tests, splits, offsets = [], [], [], [], [], []
    for condition in ["st", "do", "bp"]:
        cases = load_cases(condition)
        field, summary = summarize_cases(cases, HEADS + ["prior"])
        field_tables.append(field.assign(condition=condition, design="frozen"))
        summaries.append(summary.assign(condition=condition, design="frozen"))
        for base in ["updated", "opening", "field_opening"]:
            delta = metrics.paired_effects(
                cases, "field_update", base, "field_update_vs_" + base, 120, metrics=["auroc", "brier"]
            )
            effects.extend(dict(**row, condition=condition, design="frozen") for row in delta)
            if condition != "st" and base != "field_opening":
                for metric in ["auroc", "brier"]:
                    wide = field.pivot(index=["line", "field"], columns="method", values=metric)
                    n, est, p = sign_flip(wide.field_update - wide[base])
                    tests.append(
                        dict(
                            condition=condition,
                            comparison="field_update_vs_" + base,
                            metric=metric,
                            fields=n,
                            estimate=est,
                            p_value=p,
                        )
                    )
        if condition == "st":
            continue
        for pair in combinations(range(1, 8), 2):
            pred, fit = local_predictions(cases, pair)
            methods = HEADS + ["cal_" + m for m in HEADS] + ["local_prior"]
            if pair == (1, 2):
                field, summary = summarize_cases(pred, methods)
                field_tables.append(field.assign(condition=condition, design="two_fields"))
                summaries.append(summary.assign(condition=condition, design="two_fields"))
                offsets.extend(dict(**r, condition=condition) for r in fit)
                for base in ["field_update", "cal_updated", "local_prior", "cal_opening"]:
                    changes = metrics.paired_effects(
                        pred, "cal_field_update", base, "cal_field_update_vs_" + base, 120, metrics=["brier"]
                    )
                    effects.extend(dict(**r, condition=condition, design="two_fields") for r in changes)
            loss = pred[methods].sub(pred.by_12h.astype(float), axis=0) ** 2
            line = loss.groupby([pred.line, pred.field]).mean().groupby(level="line").mean()
            avg = line.mean() if len(line) == 3 else pd.Series(np.nan, index=methods)
            splits.append(
                dict(
                    condition=condition,
                    calibration_pair=f"{pair[0]}+{pair[1]}",
                    test_cases=len(pred),
                    **avg.to_dict(),
                )
            )
    test = pd.DataFrame(tests)
    if len(test) != 8:
        raise ValueError("expected eight primary comparisons")
    test["p_adjusted_by"] = np.where(
        test.p_value.notna(), false_discovery_control(test.p_value.fillna(1).to_numpy(), method="by"), np.nan
    )
    for name, table in [
        ("summary", pd.concat(summaries)),
        ("fields", pd.concat(field_tables)),
        ("effects", pd.DataFrame(effects)),
        ("tests", test),
        ("calibration_splits", pd.DataFrame(splits)),
        ("offsets", pd.DataFrame(offsets)),
    ]:
        table.to_csv(TABLE / f"field_normalization_{name}.csv", index=False)


if __name__ == "__main__":
    run()
