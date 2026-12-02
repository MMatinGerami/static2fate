"""Verify image/mask field identity using only spatial information in the two-hour prefix."""

import argparse
import importlib

import numpy as np
import pandas as pd

from static2fate.forecast import ROOT
from static2fate.nuclear_tracking import segment_frame

download = importlib.import_module("76_vicar_two_hours")
TABLE = ROOT / "results/tables"


def spatial_correlation(nucleus, mask):
    """Pearson correlation of two binary images at their recorded coordinates."""
    if nucleus.shape != mask.shape:
        raise ValueError("unregistered image dimensions")
    n = nucleus.size
    a, b = np.count_nonzero(nucleus), np.count_nonzero(mask)
    overlap = np.count_nonzero(nucleus & mask)
    denominator = np.sqrt(float(a * (n - a)) * float(b * (n - b)))
    return (n * overlap - a * b) / denominator if denominator else np.nan


def check_fields(nuclei, masks):
    pairs = []
    for field, frames in nuclei.items():
        for candidate, outlines in masks.items():
            same = [spatial_correlation(a, b) for a, b in zip(frames, outlines, strict=True)]
            reverse = [spatial_correlation(a, b) for a, b in zip(frames, outlines[::-1], strict=True)]
            pairs.append(
                dict(field=field, candidate=candidate, correlation=np.mean(same), reversed=np.mean(reverse))
            )
    all_pairs = pd.DataFrame(pairs)
    rows = []
    for field, g in all_pairs.groupby("field"):
        actual = g[g.candidate.eq(field)].iloc[0]
        other = g[~g.candidate.eq(field)].correlation.max()
        margin = actual.correlation - other
        rows.append(
            dict(
                field=field,
                correlation=actual.correlation,
                next_best=other,
                margin=margin,
                reversed=actual.reversed,
                nonempty=bool(np.any(masks[field])),
                passed=bool(actual.correlation >= 0.10 and margin >= 0.05),
            )
        )
    return pd.DataFrame(rows)


def run(condition):
    result = []
    for line in download.source.LINES:
        nuclei, masks = {}, {}
        for i in range(1, 8):
            field = f"{line}_{condition}_{i}"
            with (
                np.load(download.RAW / (field + ".npz")) as raw,
                np.load(download.reference_file(field, condition)) as ref,
            ):
                positions = np.searchsorted(ref["frames"], [0, 40])
                np.testing.assert_array_equal(ref["frames"][positions], [0, 40])
                np.testing.assert_array_equal(raw["frames"][[0, 40]], [0, 40])
                if condition == "bp" and raw["member"].item() != f"BLUE_{line}_Fluo_{i}.tif":
                    raise ValueError("unexpected source Hoechst member")
                nuclei[field] = [segment_frame(image) > 0 for image in raw["blue"][[0, 40]]]
                masks[field] = ref["mask"][positions] > 0
        result.append(check_fields(nuclei, masks).assign(line=line))
    frame = pd.concat(result, ignore_index=True)
    frame.to_csv(TABLE / f"online_{condition}_registration.csv", index=False)
    print(frame.groupby("line")[["nonempty", "passed"]].sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["do", "bp"])
    run(parser.parse_args().condition)
