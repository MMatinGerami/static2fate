"""Audit already-issued Hoechst forecasts against source identities and subsequent documented deaths."""

import argparse
import importlib

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from static2fate.nuclear_tracking import segment_frame
from static2fate.plate_validation import KEY, MARKERS
from static2fate.timing import load_timing_model, score_timing_tracks

replay = importlib.import_module("77_online_nuclear")
reference = importlib.import_module("62_vicar_replay")
audit = importlib.import_module("69_timing_replay")
sign_flip = importlib.import_module("75_reporter_multiplicity").signed_field_test
download = replay.download
ID = ["field", "track", "cadence"]


def reference_tables(condition, verified_fields):
    matches, labels = [], []
    for line in download.source.LINES:
        for i in range(1, 8):
            field = f"{line}_{condition}_{i}"
            if field not in verified_fields:
                continue
            with (
                np.load(download.RAW / (field + ".npz")) as raw,
                np.load(download.reference_file(field, condition)) as ref,
            ):
                frames = download.REFERENCE_FRAMES
                which = np.searchsorted(ref["frames"], frames)
                np.testing.assert_array_equal(ref["frames"][which], frames)
                np.testing.assert_array_equal(raw["frames"][frames], frames)
                blue = raw["blue"][frames]
                masks = ref["mask"][which]
                truth = reference.read_annotations(ref["labels_xlsx"].tobytes()).rename(
                    columns={"track": "source"}
                )
                labels.append(truth.assign(field=field))
            for f, image, mask in zip(frames, blue, masks, strict=True):
                nuclei = segment_frame(image)
                candidates = reference.match_nuclei(nuclei, mask, image)
                candidates["label"] = np.unique(nuclei[nuclei > 0])
                paired, _ = reference.unique_matches(candidates, 0.6)
                matches.append(
                    paired.rename(columns={"track": "source"}).assign(
                        plate="Vicar-" + line, well=condition, field=field, minute=int(f) * 3
                    )
                )
    if not matches:
        return (
            pd.DataFrame(columns=KEY[:-1] + ["minute", "label", "source", *MARKERS]),
            pd.DataFrame(columns=["field", "source", "death_type", "death_minute"]),
        )
    return pd.concat(matches, ignore_index=True), pd.concat(labels, ignore_index=True)


def attach_reference(issued, tracks, matches, labels, model):
    # All labels are joined *after* scores have been issued. Each forecast belongs to its opening detection.
    assignments = matches[["field", "minute", "label", "source"]]
    linked = tracks.merge(assignments, on=["field", "minute", "label"], how="left", validate="many_to_one")
    endpoints = linked[linked.minute.eq(120)][ID + ["source"]].rename(columns={"source": "at_two"})
    origin = linked[linked.minute.eq(0)][ID + ["source"]]
    scored = issued.merge(origin, on=ID, validate="one_to_one", how="left")
    scored = scored.merge(endpoints, on=ID, validate="one_to_one", how="left")
    scored = scored.merge(
        labels[["field", "source", "death_type", "death_minute"]],
        on=["field", "source"],
        how="left",
        validate="many_to_one",
    )
    identified = linked.rename(columns={"source": "observed_source"}).merge(origin, on=ID, validate="many_to_one")
    bad = (
        identified.source.notna()
        & identified.observed_source.notna()
        & identified.source.ne(identified.observed_source)
    )
    disagreed = identified[bad][ID].drop_duplicates().assign(any_switch=True)
    scored = scored.merge(disagreed, on=ID, how="left", validate="one_to_one")
    scored["any_switch"] = scored.any_switch.eq(True)
    assisted = matches.rename(columns={"source": "track"})[KEY + ["minute", *MARKERS]]
    if len(assisted):
        aided = score_timing_tracks(assisted, model)[["field", "track", "score"]].rename(
            columns={"track": "source", "score": "assisted"}
        )
        scored = scored.merge(aided, on=["field", "source"], how="left", validate="many_to_one")
    else:
        scored["assisted"] = np.nan
    updated = scored.updated.notna()
    anchored = scored.source.notna()
    check = updated & anchored & scored.at_two.notna()
    return scored.assign(
        line=scored.plate.str.removeprefix("Vicar-"),
        by_12h=scored.death_minute.le(720),
        known=scored.death_type.isin([1, 2]) & scored.death_minute.gt(120),
        lead_2h=scored.death_type.isin([1, 2]) & scored.death_minute.ge(240),
        matched=anchored,
        issued_update=updated,
        confirmed=check & scored.source.eq(scored.at_two),
        switched=check & scored.source.ne(scored.at_two),
        unresolved=updated & anchored & scored.at_two.isna(),
        no_baseline_id=updated & ~anchored,
    )


def comparisons(cells):
    for cadence in [3, 30]:
        cases = cells[cells.cadence.eq(cadence)]
        reached = cases[cases.issued_update]
        yield cadence, "update_vs_opening", reached, "updated", "opening"
        yield cadence, "fallback_vs_opening", cases, "fallback", "opening"
        yield cadence, "update_vs_assisted", reached[reached.assisted.notna()], "updated", "assisted"
        if cadence == 30:
            yield cadence, "changes_vs_update", reached, "changes", "updated"
    fast = cells[cells.cadence.eq(3) & cells.issued_update]
    slow = cells[cells.cadence.eq(30) & cells.issued_update][KEY + ["updated"]].rename(
        columns={"updated": "half_hour"}
    )
    paired = fast.merge(slow, on=KEY, validate="one_to_one")
    yield 3, "3min_vs_30min", paired, "updated", "half_hour"
    yield 3, "common_update_vs_opening", paired, "updated", "opening"
    yield 30, "common_update_vs_opening", paired, "half_hour", "opening"


def evaluate(scored):
    effects, details, tests = [], [], []
    for window in ["lead_2h", "known"]:
        for cadence, name, group, new, old in comparisons(scored[scored[window]]):
            meta = dict(eligibility=window, cadence=cadence, comparison=name)
            for k, method in enumerate([new, old]):
                fields = audit.field_metrics(group, method)
                details.append(fields.assign(**meta, method=method))
                if k == 0:
                    first = fields.set_index(["line", "field"]).auroc
            rows = audit.paired_effects(group, new, old, name, 120, metrics=["auroc", "brier", "concordance"])
            effects.extend(dict(**row, eligibility=window, cadence=cadence) for row in rows)
            if window == "lead_2h" and cadence == 30 and name in {"update_vs_opening", "changes_vs_update"}:
                last = fields.set_index(["line", "field"]).auroc
                n, estim, p = sign_flip(first - last)
                tests.append(dict(comparison=name, fields=n, estimate=estim, p_value=p))
    effect_columns = [
        "comparison",
        "minute",
        "line",
        "metric",
        "fields",
        "cells",
        "estimate",
        "ci_low",
        "ci_high",
        "eligibility",
        "cadence",
    ]
    return (
        pd.concat(details, ignore_index=True),
        pd.DataFrame(effects, columns=effect_columns),
        pd.DataFrame(tests),
    )


def main(condition, phase_sensitivity=False):
    work = replay.WORK / condition
    # Reading these artifacts first also ensures this treatment was scored independently.
    issued = pd.read_parquet(work / "issued.parquet")
    tracks = pd.read_parquet(work / "tracks.parquet")
    registration = pd.read_csv(audit.TABLE / f"online_{condition}_registration.csv")
    verified = registration.loc[registration.passed, "field"] if condition == "bp" else registration.field
    verified = set(verified)
    prefix = f"online_{condition}"
    if phase_sensitivity:
        phase = pd.read_csv(audit.TABLE / "online_phase_registration.csv")
        controls = phase[phase.condition.eq("do")]
        if set(controls.field) != {f"DU145_do_{i}" for i in range(1, 8)} or not controls.passed.all():
            print("The phase registration control failed; no expanded-cohort analysis.")
            return
        extra = set(phase.loc[phase.condition.eq("bp") & phase.passed, "field"]) - verified
        if not extra:
            print("Phase registration supplied no additional verified fields.")
            return
        verified.update(extra)
        prefix += "_phase"
    matches, labels = reference_tables(condition, verified)
    scored = attach_reference(issued, tracks, matches, labels, load_timing_model(replay.NUCLEAR))
    scored.to_parquet(work / ("audited_phase.parquet" if phase_sensitivity else "audited.parquet"), index=False)
    coverage = scored.groupby(["line", "field", "cadence"], as_index=False).agg(
        baseline=("track", "size"),
        matched=("matched", "sum"),
        annotated=("death_type", "count"),
        known=("known", "sum"),
        lead_2h=("lead_2h", "sum"),
        issued=("issued_update", "sum"),
        confirmed=("confirmed", "sum"),
        switched=("switched", "sum"),
        unresolved=("unresolved", "sum"),
        no_baseline_id=("no_baseline_id", "sum"),
        any_observed_switch=("any_switch", "sum"),
    )
    details, effects, tests = evaluate(scored)
    for name, table in [("coverage", coverage), ("fields", details), ("effects", effects)]:
        table.to_csv(audit.TABLE / f"{prefix}_{name}.csv", index=False)
    if phase_sensitivity:
        return
    complete = condition != "bp" or registration.loc[registration.nonempty, "passed"].all()
    tests["complete_registration"] = complete
    if not complete:
        tests[["estimate", "p_value"]] = np.nan
    tests.assign(condition=condition).to_parquet(work / "tests.parquet", index=False)


def adjust():
    tests = pd.concat(
        [pd.read_parquet(replay.WORK / c / "tests.parquet") for c in ["do", "bp"]], ignore_index=True
    )
    for _, g in tests.groupby("comparison"):
        if sorted(g.condition) != ["bp", "do"]:
            raise ValueError("missing a prespecified treatment")
        adj = false_discovery_control(g.p_value.fillna(1).to_numpy(), method="by")
        tests.loc[g.index, "p_adjusted_by"] = np.where(g.p_value.isna(), np.nan, adj)
    tests.to_csv(audit.TABLE / "online_nuclear_tests.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["do", "bp", "bp-phase", "adjust"])
    action = parser.parse_args().condition
    if action == "adjust":
        adjust()
    elif action == "bp-phase":
        main("bp", phase_sensitivity=True)
    else:
        main(action)
