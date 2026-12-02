"""Fetch bounded two-hour Hoechst prefixes and separate reference files for a tracking replay."""

import argparse
import importlib
import tempfile
from pathlib import Path

import numpy as np

from static2fate.forecast import ROOT

source = importlib.import_module("61_vicar_subset")
RAW = ROOT / "data/raw/vicar_two_hours"
FRAMES = np.arange(41)
REFERENCE_FRAMES = FRAMES[::10]


def save_prefix(path, **arrays):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        local = Path(tmp) / path.name
        np.savez_compressed(local, **arrays)
        local.replace(path)


def reference_file(field, condition):
    if condition == "do":
        return ROOT / "data/raw/vicar_doxorubicin" / (field + ".npz")
    return RAW / (field + "_reference.npz")


def fetch(condition):
    RAW.mkdir(exist_ok=True, parents=True)
    for line in source.LINES:
        fields = [f"{line}_{condition}_{i}" for i in range(1, 8)]
        missing = [field for field in fields if not (RAW / (field + ".npz")).exists()]
        if missing:
            with source.archive(4531900, line + "_fluorescence.zip") as archive:
                for field in missing:
                    member = field.replace("_bp_", "_Fluo_") if condition == "bp" else field
                    blue = source.sampled_pages(archive, f"BLUE_{member}.tif", FRAMES)
                    if blue.shape != (41, 600, 600) or not np.isfinite(blue).all():
                        raise ValueError(f"invalid Hoechst series in {field}")
                    save_prefix(RAW / (field + ".npz"), frames=FRAMES, blue=blue, member=f"BLUE_{member}.tif")
                    print(field, flush=True)
        missing = [field for field in fields if not reference_file(field, condition).exists()]
        if missing and condition == "do":
            # Use the same immutable 13-frame file as the preceding shape experiment.
            importlib.import_module("67_vicar_shapes").fetch_doxorubicin(line)
        elif missing:
            with source.archive(2601562, f"QPI_annotated_timelapse_{line}.zip") as archive:
                for field in missing:
                    mask = source.sampled_pages(archive, f"mask_{field}.tif", REFERENCE_FRAMES)
                    ids = mask.astype(np.uint16)
                    if ids.shape != (5, 600, 600) or not np.array_equal(mask, ids):
                        raise ValueError(f"invalid mask series in {field}")
                    sheet = archive.read(f"labels_{field}.xlsx")
                    save_prefix(
                        reference_file(field, condition),
                        frames=REFERENCE_FRAMES,
                        mask=ids,
                        labels_xlsx=np.frombuffer(sheet, dtype="uint8"),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["do", "bp"])
    fetch(parser.parse_args().condition)
