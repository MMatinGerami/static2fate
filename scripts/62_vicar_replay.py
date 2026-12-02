"""Replay frozen HeLa warnings on registered fluorescence and cell IDs from Vicar et al."""

import argparse
import importlib
import io
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from static2fate.fields import segment_nuclei_classical
from static2fate.forecast import OUT, ROOT
from static2fate.plate_validation import KEY, MODEL, RELATIVE_MODEL, load_model, replay, summarize

SOURCE = importlib.import_module("61_vicar_subset")
TABLE = ROOT / "results/tables"
LENGTH_SCALE = 0.325 * 1.59  # development pixel length in external pixels
OVERLAPS = (0.6, 0.8)


def read_annotations(data):
    """Read the three numeric columns, including an empty death frame in ambiguous cases."""
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
    lookup = ["".join(si.itertext()) for si in strings]
    rows = []
    for row in sheet.findall(".//{*}row"):
        values = {}
        for cell in row.findall("{*}c"):
            raw = cell.findtext("{*}v")
            if raw is not None:
                values[cell.attrib["r"].rstrip("0123456789")] = (
                    lookup[int(raw)] if cell.get("t") == "s" else float(raw)
                )
        if values:
            rows.append([values.get(col) for col in "ABC"])
    if rows[0] != ["cell_num", "death_type", "death_frame"]:
        raise ValueError("unexpected annotation header")
    frame = pd.DataFrame(rows[1:], columns=["track", "death_type", "death_frame"])
    if frame.track.isna().any() or frame.track.duplicated().any():
        raise ValueError("missing or duplicate cell ID")
    frame["track"] = frame.track.astype(int)
    frame["death_minute"] = (frame.death_frame - 1) * 3  # published MATLAB frame numbers start at one
    return frame


def match_nuclei(nuclei, cells, intensity):
    """One row per nucleus, including unmatched objects in the coverage counts."""
    fg = nuclei > 0
    k = int(cells.max()) + 1
    nuclear_id = nuclei[fg].astype(int)
    area = np.bincount(nuclear_id, minlength=int(nuclei.max()) + 1)
    pairs = np.bincount(nuclear_id * k + cells[fg], minlength=len(area) * k).reshape(-1, k)
    pairs[:, 0] = 0
    partner = pairs.argmax(axis=1)
    idx = np.flatnonzero(area)
    signal = np.bincount(nuclear_id, weights=intensity[fg], minlength=len(area))
    return pd.DataFrame(
        dict(
            track=partner[idx],
            overlap=pairs[idx, partner[idx]] / area[idx],
            area=area[idx] / LENGTH_SCALE**2,
            hoechst_nuc_mean=signal[idx] / area[idx],
        )
    )


def unique_matches(candidates, cutoff):
    passing = candidates[candidates.overlap >= cutoff]
    return passing[~passing.track.duplicated(keep=False)], len(passing)


def measure_field(path, line, field, start_hour=0):
    with np.load(path) as src:
        desired = SOURCE.FRAMES + start_hour * 20
        indices = np.searchsorted(src["frames"], desired)
        np.testing.assert_array_equal(src["frames"][indices], desired)
        intensity, cells = src["blue"][indices], src["mask"][indices]
        nuclei = segment_nuclei_classical(
            intensity,
            sigma=2 * LENGTH_SCALE,
            min_area=round(80 * LENGTH_SCALE**2),
            min_distance=round(9 * LENGTH_SCALE),
        )
        annotations = read_annotations(src["labels_xlsx"].tobytes()).assign(field=field, line=line)
    annotations["source_baseline"] = annotations.track.isin(np.unique(cells[0]))
    observations, coverage = [], []
    for i, minute in enumerate(SOURCE.FRAMES * 3):
        candidates = match_nuclei(nuclei[i], cells[i], intensity[i])
        background = np.median(intensity[i][(cells[i] == 0) & (nuclei[i] == 0)])
        for cutoff in OVERLAPS:
            matched, passing = unique_matches(candidates, cutoff)
            coverage.append(
                dict(
                    line=line,
                    field=field,
                    overlap=cutoff,
                    minute=minute,
                    nuclei=len(candidates),
                    source_cells=np.count_nonzero(np.unique(cells[i])),
                    passing=passing,
                    unique=len(matched),
                )
            )
            observations.append(
                matched.drop(columns="overlap").assign(
                    plate="Vicar-" + line,
                    well="st",
                    field=field,
                    minute=minute,
                    dose_nM=500.0,
                    field_background=background,
                    overlap=cutoff,
                    line=line,
                )
            )
    return pd.concat(observations, ignore_index=True), pd.DataFrame(coverage), annotations


def stats(group, start_hour=0):
    s = summarize(group)
    since_start = group.death_minute - start_hour * 60
    death = group.death_type.isin([1, 2]) & since_start.between(0, 360)
    lead = since_start - group.first_alert_minute
    s.update(
        annotated_any=int(group.death_type.notna().sum()),
        annotated_deaths_6h=int(death.sum()),
        death_warned_30_to_60=int((death & lead.between(30, 60)).sum()),
        crossing_before_death=int((death & (group.crossing_minute <= since_start)).sum()),
        first_alerts=int(group.first_alert_minute.notna().sum()),
    )
    return s


def run_window(start_hour):
    suffix = "_6to18.npz" if start_hour else ".npz"
    observations, coverage, annotations = [], [], []
    for line in ["DU145"] if start_hour else SOURCE.LINES:
        for index in range(1, 8):
            field = f"{line}_st_{index}"
            obs, counts, lab = measure_field(SOURCE.RAW / (field + suffix), line, field, start_hour)
            observations.append(obs)
            coverage.append(counts)
            annotations.append(lab)
    records = pd.concat(observations, ignore_index=True)
    truth = pd.concat(annotations, ignore_index=True)
    result, summary = [], []
    dest = OUT / "vicar" / f"from_{start_hour}h"
    dest.mkdir(parents=True, exist_ok=True)
    for cutoff, data in records.groupby("overlap"):
        if cutoff == OVERLAPS[0]:
            data.to_parquet(dest / "all_matched_observations.parquet", index=False)
        base = data.loc[data.minute.eq(0), KEY]
        data = data.merge(base, on=KEY, how="inner", validate="many_to_one")
        data.to_parquet(dest / f"tracks_overlap{round(100 * cutoff)}.parquet", index=False)
        for method, model in [("relative", RELATIVE_MODEL), ("absolute", MODEL)]:
            cells, windows = replay(data, load_model(model))
            cells = cells.merge(
                truth.drop(columns="line"), on=["field", "track"], how="left", validate="one_to_one"
            )
            eligible = windows.merge(
                truth[["field", "track", "death_minute"]],
                on=["field", "track"],
                how="left",
                validate="many_to_one",
            )
            lead = eligible.death_minute - start_hour * 60 - eligible.minute
            possible = eligible.loc[lead.between(30, 60), KEY].drop_duplicates().assign(eligible_death_cutoff=True)
            cells = cells.merge(possible, on=KEY, how="left", validate="one_to_one")
            cells = cells.assign(line=cells.plate.str.removeprefix("Vicar-"), model=method, overlap=cutoff)
            result.append(cells)
            for line, subset in cells.groupby("line"):
                for field, frame in [("all", subset), *subset.groupby("field")]:
                    source = truth[(truth.line == line) & truth.source_baseline]
                    if field != "all":
                        source = source[source.field == field]
                    known = source.death_type.isin([1, 2]) & (source.death_minute - start_hour * 60).between(
                        0, 360
                    )
                    matched_death = frame.death_type.isin([1, 2]) & (frame.death_minute - start_hour * 60).between(
                        0, 360
                    )
                    summary.append(
                        dict(
                            line=line,
                            field=field,
                            model=method,
                            overlap=cutoff,
                            source_annotated_baseline=len(source),
                            source_deaths_6h=int(known.sum()),
                            deaths_with_eligible_cutoff=int(
                                (matched_death & frame.eligible_death_cutoff.eq(True)).sum()
                            ),
                            **stats(frame, start_hour),
                        )
                    )
    pd.concat(result, ignore_index=True).to_parquet(dest / "first_alerts.parquet", index=False)
    return pd.DataFrame(summary).assign(start_hour=start_hour), pd.concat(coverage, ignore_index=True).assign(
        start_hour=start_hour
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--later-du145", action="store_true")
    later = parser.parse_args().later_du145
    prefix = "vicar_later" if later else "vicar"
    scores, coverage = zip(*(run_window(h) for h in ([6, 12] if later else [0])), strict=True)
    pd.concat(scores, ignore_index=True).to_csv(TABLE / (prefix + "_warning.csv"), index=False)
    pd.concat(coverage, ignore_index=True).to_csv(TABLE / (prefix + "_coverage.csv"), index=False)


if __name__ == "__main__":
    main()
