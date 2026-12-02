"""Measure same-cell spatial support and evaluate already-issued opening-cohort forecasts."""

import importlib

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from static2fate.patch_alignment import METHODS, OFFSETS, same_cell_fraction
from static2fate.plate_validation import KEY

study = importlib.import_module("88_patch_alignment")
audit = importlib.import_module("84_field_normalization_audit")
TABLE = audit.TABLE


def geometry_field(directory, field, condition, anchors):
    anchored = anchors.set_index("track").source
    rows = []
    with (
        np.load(directory / (field + ".npz")) as path,
        np.load(study.replay.download.reference_file(field, condition)) as ref,
    ):
        np.testing.assert_array_equal(path["offsets"], OFFSETS)
        track = path["track"]
        if set(anchored.index) != set(track):
            raise ValueError(f"{field}: different opening cohorts")
        src = anchored.loc[track].fillna(0).to_numpy(dtype=int)
        frames = study.replay.download.REFERENCE_FRAMES
        idx = np.searchsorted(ref["frames"], frames)
        np.testing.assert_array_equal(ref["frames"][idx], frames)
        masks = ref["mask"][idx]
        for method in METHODS:
            origins = path[method + "_origins"]
            weights = path[method + "_weights"]
            centers = path[method + "_centers"]
            for t, mask in enumerate(masks[1:]):
                keep = (src > 0) & np.isin(src, np.unique(mask))
                pos = centers[t, keep]
                frac = same_cell_fraction(mask, src[keep], origins[t, keep], weights[t, keep])
                point = mask[pos[:, 0], pos[:, 1]]
                rows.append(
                    dict(
                        method=method,
                        minute=(t + 1) * 30,
                        opening=len(track),
                        anchored=(src > 0).sum(),
                        present=keep.sum(),
                        fraction=frac.mean() if len(frac) else np.nan,
                        center_correct=(point == src[keep]).mean() if len(frac) else np.nan,
                        center_wrong=((point > 0) & (point != src[keep])).mean() if len(frac) else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def field_effect(delta):
    samples, means = [], []
    for i, (_, g) in enumerate(delta.dropna().sort_index().groupby(level="line")):
        x = g.to_numpy()
        draws = np.random.default_rng(42 + i).integers(len(x), size=(2000, len(x)))
        samples.append(x[draws].mean(axis=1))
        means.append(x.mean())
    if len(means) != 3:
        return np.nan, np.nan, np.nan
    ci = np.percentile(np.mean(samples, axis=0), [2.5, 97.5])
    return np.mean(means), *ci


def summarize_geometry(fields):
    grouped = ["condition", "minute", "method"]
    per = fields.groupby([*grouped, "line"], as_index=False).agg(
        cells=("present", "sum"),
        fields=("fraction", "count"),
        fraction=("fraction", "mean"),
        center_correct=("center_correct", "mean"),
        center_wrong=("center_wrong", "mean"),
    )
    macro = per.groupby(grouped, as_index=False).agg(
        cells=("cells", "sum"),
        fields=("fields", "sum"),
        fraction=("fraction", "mean"),
        center_correct=("center_correct", "mean"),
        center_wrong=("center_wrong", "mean"),
    )
    summaries = pd.concat([per, macro.assign(line="equal_line_mean")], ignore_index=True)
    effects = []
    for (condition, minute), block in fields.groupby(["condition", "minute"]):
        wide = block.pivot(index=["line", "field"], columns="method", values="fraction")
        for a, b in [
            ("hard", "fixed"),
            ("soft", "fixed"),
            ("distance", "fixed"),
            ("soft", "distance"),
            ("soft", "hard"),
        ]:
            delta = wide[a] - wide[b]
            estimate, lo, hi = field_effect(delta)
            primary = minute == 120 and (a, b) in [("hard", "fixed"), ("soft", "fixed")]
            p = audit.sign_flip(delta)[2] if primary else np.nan
            effects.append(
                dict(
                    condition=condition,
                    minute=minute,
                    a=a,
                    b=b,
                    fields=delta.count(),
                    estimate=estimate,
                    ci_low=lo,
                    ci_high=hi,
                    primary=primary,
                    p=p,
                )
            )
    effects = pd.DataFrame(effects)
    keep = effects.primary
    if keep.sum() != 4:
        raise ValueError("expected four primary comparisons")
    effects.loc[keep, "q_by"] = false_discovery_control(
        effects.loc[keep, "p"].fillna(1).to_numpy(), method="by"
    )
    return summaries, effects


def fate(issued, anchors, condition):
    # Keep every recipient of the opening prediction. Use fallback automatically on a missed update.
    methods = ["opening", "centroid", *METHODS]
    base = anchors[
        KEY + ["line", "by_12h", "death_minute", "lead_2h", "opening", "fallback", "issued_update"]
    ].rename(columns={"fallback": "centroid"})
    coverage = []
    for method, group in issued.groupby("method"):
        chosen = group[KEY + ["opening", "updated", "fallback", "label_2h"]].rename(
            columns={"fallback": method, "opening": "check", "updated": "update"}
        )
        merged = base.merge(chosen, on=KEY, how="outer", validate="one_to_one", indicator=True)
        if not merged["_merge"].eq("both").all():
            raise ValueError("opening cohorts differ")
        np.testing.assert_allclose(merged.opening, merged.check, rtol=2e-6, atol=2e-7, equal_nan=False)
        for population, sub in [("all", merged), ("eligible", merged[merged.lead_2h])]:
            reached = sub[sub["update"].notna()]
            coverage.append(
                dict(
                    condition=condition,
                    population=population,
                    method=method,
                    opening=len(sub),
                    updated=len(reached),
                    duplicate_readouts=reached.duplicated(KEY[:-1] + ["label_2h"], keep=False).sum(),
                )
            )
        base = merged.drop(columns=["check", "update", "label_2h", "_merge"])
    cases = base[base.lead_2h]
    for population, sub in [("all", base), ("eligible", cases)]:
        coverage.append(
            dict(
                condition=condition,
                population=population,
                method="centroid",
                opening=len(sub),
                updated=sub.issued_update.sum(),
                duplicate_readouts=0,
            )
        )
    _, summary = audit.summarize_cases(cases, methods)
    contrasts = [(m, "opening") for m in methods if m != "opening"] + [
        ("hard", "fixed"),
        ("soft", "fixed"),
        ("hard", "centroid"),
        ("soft", "centroid"),
    ]
    effects = []
    for a, b in contrasts:
        effects.extend(
            audit.metrics.paired_effects(cases, a, b, a + "_vs_" + b, 120, metrics=["auroc", "brier"])
        )
    return (
        summary.assign(condition=condition),
        pd.DataFrame(effects).assign(condition=condition),
        pd.DataFrame(coverage),
    )


def main():
    all_fields, all_fates, all_effects, all_coverage = [], [], [], []
    for condition in ["do", "bp"]:
        directory = study.WORK / condition
        issued = pd.read_parquet(directory / "issued.parquet")
        raw = (
            study.replay.WORK
            / condition
            / ("audited_phase.parquet" if condition == "bp" else "audited.parquet")
        )
        anchors = pd.read_parquet(raw).query("cadence==30")
        if anchors.field.nunique() != 21 or anchors.duplicated(KEY).any():
            raise ValueError("expected 21 verified fields and one row per opening nucleus")
        for (line, field), group in anchors.groupby(["line", "field"]):
            all_fields.append(
                geometry_field(directory, field, condition, group).assign(
                    field=field, line=line, condition=condition
                )
            )
        summary, effects, coverage = fate(issued, anchors, condition)
        all_fates.append(summary)
        all_effects.append(effects)
        all_coverage.append(coverage)
    fields = pd.concat(all_fields)
    geometry, contrasts = summarize_geometry(fields)
    for name, table in [
        ("fields", fields),
        ("geometry", geometry),
        ("effects", contrasts),
        ("fate", pd.concat(all_fates)),
        ("fate_effects", pd.concat(all_effects)),
        ("coverage", pd.concat(all_coverage)),
    ]:
        table.to_csv(TABLE / ("patch_alignment_" + name + ".csv"), index=False)


if __name__ == "__main__":
    main()
