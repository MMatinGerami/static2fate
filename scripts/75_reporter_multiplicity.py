"""Audit multiplicity across the 14 planned three-line reporter AUROC comparisons."""

import importlib

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from static2fate.forecast import OUT, ROOT

audit = importlib.import_module("69_timing_replay")


def signed_field_test(deltas):
    """Two-sided Monte Carlo sign flip of paired field effects with equal total weight per line."""
    d = deltas.dropna().sort_index()
    sizes = d.groupby(level="line").transform("size")
    nlines = d.index.get_level_values("line").nunique()
    if nlines != 3:
        return len(d), np.nan, np.nan
    w = (d / (nlines * sizes)).to_numpy()
    observed = w.sum()
    # Use the same seed/order for reproducibility. The +1 correction includes the observed assignment.
    draws = np.random.default_rng(42).integers(0, 2, size=(19999, len(d)), dtype=np.int8) * 2 - 1
    null = draws @ w
    exceed = np.count_nonzero(np.abs(null) >= abs(observed) - 1e-14)
    return len(d), observed, (1 + exceed) / (1 + len(null))


def comparisons(pred):
    for minute, table in pred.groupby("minute"):
        cases = table[table.visible & table.known & table.death_minute.ge(minute + 120)]
        for subtype in ["all", 1, 2]:
            group = cases if subtype == "all" else cases[cases.death_type.eq(subtype)]
            yield minute, subtype, "add_reporter", group, "shape"
        if minute == 360:
            paired = audit.attach_score(cases, pred[pred.minute.eq(120)], "reporter")
            yield minute, "all", "6h_vs_retained_2h", paired, "retained"


def main():
    directory = ROOT / "results/tables"
    rows = []
    for drug in ["st", "do"]:
        pred = pd.read_parquet(OUT / "vicar/updates" / (drug + "_reporter.parquet"))
        published = pd.read_csv(directory / f"timing_{drug}_reporter_effects.csv")
        published = published.query("line=='equal_line_mean' and metric=='auroc'").copy()
        published["subtype"] = published.death_type.replace({"1.0": "1", "2.0": "2"})
        reference = published.set_index(["minute", "subtype", "comparison"]).estimate
        for minute, subtype, comparison, group, baseline in comparisons(pred):

            def values(name):
                return audit.field_metrics(group, name).set_index(["line", "field"]).auroc

            fields, effect, pvalue = signed_field_test(values("reporter") - values(baseline))
            expected = reference.get((minute, str(subtype), comparison), np.nan)
            np.testing.assert_allclose(effect, expected, rtol=0, atol=1e-14, equal_nan=True)
            rows.append(
                dict(
                    drug=drug,
                    minute=minute,
                    death_type=subtype,
                    comparison=comparison,
                    mixed_fields=fields,
                    estimate=effect,
                    p_value=pvalue,
                )
            )
    report = pd.DataFrame(rows)
    if len(report) != 14:
        raise ValueError("expected fourteen planned comparisons")
    adjusted = false_discovery_control(report.p_value.fillna(1).to_numpy(), method="by")
    report["p_adjusted_by"] = np.where(report.p_value.isna(), np.nan, adjusted)
    report.to_csv(directory / "timing_reporter_multiplicity.csv", index=False)


if __name__ == "__main__":
    main()
