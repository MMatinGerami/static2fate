"""Measure the public green reporter only inside same-frame tracked cells; cache small tables."""

import argparse
import hashlib
import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from static2fate.forecast import DATA, ROOT

source = importlib.import_module("61_vicar_subset")
CACHE = DATA.parent / "vicar_reporter"


def reporter_frame(image, mask):
    if image.ndim != 2 or image.shape != mask.shape or not np.isfinite(image).all():
        raise ValueError("invalid paired fluorescence and whole-cell mask")
    if not np.issubdtype(mask.dtype, np.integer) or (mask < 0).any():
        raise ValueError("expected nonnegative integer cell IDs")
    if not (mask == 0).any():
        raise ValueError("no image background")
    background = float(np.median(image[mask == 0]))
    ids = np.unique(mask)
    ids = ids[ids > 0]
    means = ndimage.mean(image, labels=mask, index=ids)
    p90 = (
        ndimage.labeled_comprehension(image, mask, ids, lambda v: np.percentile(v, 90), float, np.nan)
        if len(ids)
        else np.array([], dtype=float)
    )
    return pd.DataFrame(
        dict(
            track=ids,
            caspase_mean=np.maximum(0, means - background),
            caspase_p90=np.maximum(0, p90 - background),
            green_background=background,
        )
    )


def build(condition):
    dest = CACHE / condition
    dest.mkdir(parents=True, exist_ok=True)
    mask_root = source.RAW if condition == "st" else ROOT / "data/raw/vicar_doxorubicin"
    for line in source.LINES:
        missing = [
            f"{line}_{condition}_{i}"
            for i in range(1, 8)
            if not (dest / f"{line}_{condition}_{i}.parquet").exists()
        ]
        if not missing:
            continue
        with source.archive(4531900, f"{line}_fluorescence.zip") as archive:
            for field in missing:
                with np.load(mask_root / (field + ".npz")) as data:
                    np.testing.assert_array_equal(data["frames"], source.FRAMES)
                    masks = data["mask"]
                green = source.sampled_pages(archive, f"GREEN_{field}.tif", source.FRAMES)
                if green.shape != masks.shape:
                    raise ValueError(f"unmatched green series for {field}")
                digest = hashlib.sha256(green.tobytes()).hexdigest()
                tables = []
                for frame, image, mask in zip(source.FRAMES, green, masks, strict=True):
                    tables.append(
                        reporter_frame(image, mask).assign(
                            plate="Vicar-" + line,
                            well=condition,
                            field=field,
                            minute=int(frame) * 3,
                            green_sha256=digest,
                        )
                    )
                with tempfile.TemporaryDirectory(dir=dest) as tmp:
                    local = Path(tmp) / (field + ".parquet")
                    pd.concat(tables, ignore_index=True).to_parquet(local, index=False)
                    local.replace(dest / local.name)
                print(field, flush=True)


def read_reporter(condition):
    files = [CACHE / condition / f"{line}_{condition}_{i}.parquet" for line in source.LINES for i in range(1, 8)]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["st", "do"])
    build(parser.parse_args().condition)
