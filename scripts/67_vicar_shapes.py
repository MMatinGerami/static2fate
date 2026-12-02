"""Build small longitudinal shape tables from the Vicar whole-cell mask movies."""

import argparse
import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from static2fate.forecast import OUT, ROOT
from static2fate.timing import cell_shapes

source = importlib.import_module("61_vicar_subset")
read_annotations = importlib.import_module("62_vicar_replay").read_annotations


def fetch_doxorubicin(line):
    root = ROOT / "data/raw/vicar_doxorubicin"
    root.mkdir(exist_ok=True, parents=True)
    missing = [i for i in range(1, 8) if not (root / f"{line}_do_{i}.npz").is_file()]
    if missing:
        with source.archive(2601562, f"QPI_annotated_timelapse_{line}.zip") as data:
            for i in missing:
                stem = f"{line}_do_{i}"
                mask = source.sampled_pages(data, f"mask_{stem}.tif", source.FRAMES)
                ids = mask.astype(np.uint16)
                if mask.shape != (13, 600, 600) or not np.array_equal(mask, ids):
                    raise ValueError(f"invalid masks in {stem}")
                labels = data.read(f"labels_{stem}.xlsx")
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    f = Path(tmp) / (stem + ".npz")
                    np.savez_compressed(
                        f, mask=ids, frames=source.FRAMES, labels_xlsx=np.frombuffer(labels, np.uint8)
                    )
                    f.replace(root / f.name)
                print(stem, flush=True)
    return root


def build(condition):
    shapes, annotations = [], []
    for line in source.LINES:
        root = source.RAW if condition == "st" else fetch_doxorubicin(line)
        for i in range(1, 8):
            field = f"{line}_{condition}_{i}"
            with np.load(root / (field + ".npz")) as data:
                np.testing.assert_array_equal(data["frames"], source.FRAMES)
                keys = dict(plate="Vicar-" + line, well=condition, field=field)
                annotations.append(read_annotations(data["labels_xlsx"].tobytes()).assign(**keys, line=line))
                for frame, mask in zip(source.FRAMES, data["mask"], strict=True):
                    shapes.append(cell_shapes(mask).assign(**keys, minute=int(frame) * 3))
    dest = OUT / "vicar" / ("shape_" + condition)
    dest.mkdir(parents=True, exist_ok=True)
    pd.concat(shapes, ignore_index=True).to_parquet(dest / "observations.parquet", index=False)
    pd.concat(annotations, ignore_index=True).to_parquet(dest / "annotations.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["st", "do"], help="do fetches public mask subsets on first use")
    build(parser.parse_args().condition)
