"""Build the forecast cohort using first-frame scaling and measured per-frame centroids."""

import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

base = importlib.import_module("09_train_flow")
audit = importlib.import_module("46_label_audit")
OUT = base.P / "observed"
IMAGES = base.ROOT / "data/raw/images"


def build(directory, labels):
    n = len(labels)
    pixels = np.lib.format.open_memmap(
        directory / "pixels.npy", mode="w+", dtype=np.uint8, shape=(n, 13, 3, 128, 128)
    )
    measurements = np.full((n, 13, len(audit.HAND)), np.nan, np.float32)
    for field, lab in labels.groupby("well_fov"):
        table = pd.read_parquet(base.P / "tracks" / f"{field}.parquet")
        table["track"] = field + "_" + table.particle.astype(str)
        index = pd.MultiIndex.from_product([lab.track, range(1, 14)], names=["track", "frame"])
        aligned = table.set_index(["track", "frame"]).reindex(index)
        measurements[lab.index] = aligned[audit.HAND].to_numpy().reshape(-1, 13, len(audit.HAND))
        pos = aligned[["y", "x"]].groupby(level="track", sort=False).ffill().to_numpy().reshape(-1, 13, 2)
        if not np.isfinite(pos).all():
            raise ValueError(f"{field} lacks a first observed location")
        coords = np.rint(pos).astype(int)
        for channel, c in enumerate([1, 2, 4]):
            for f in range(13):
                im = tifffile.imread(IMAGES / f"{field}_T{f + 1:04d}_Z0001_C{c:02d}.tif")
                if f == 0:
                    lo, hi = np.percentile(im, [0.5, 99.8])
                    if hi <= lo:
                        raise ValueError(f"constant first frame at {field}, channel {c}")
                scaled = np.pad(
                    np.clip((im.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8), 64
                )
                for i, (y, x) in zip(lab.index, coords[:, f], strict=True):
                    pixels[i, f, channel] = scaled[y : y + 128, x : x + 128]
        print(field, flush=True)
    pixels.flush()
    np.savez(
        directory / "cohort.npz",
        track=labels.track.to_numpy(dtype=str),
        dose=labels.dose_nM,
        fate=base.fate_classes(labels.track, 3).numpy(),
        hand=measurements,
        columns=np.asarray(audit.HAND),
    )


def main():
    labels = pd.read_parquet(base.P / "fate_labels.parquet")
    labels = labels[labels.dose_nM.isin(base.DOSES)].sort_values("track").reset_index(drop=True)
    if OUT.is_dir():
        with np.load(OUT / "cohort.npz") as cohort:
            matching = np.array_equal(cohort["track"], labels.track.to_numpy(dtype=str))
        pixels = np.load(OUT / "pixels.npy", mmap_mode="r")
        if not matching or pixels.shape != (len(labels), 13, 3, 128, 128):
            raise ValueError(f"{OUT} belongs to a different cohort")
        print(f"Using the existing first-frame-scaled cache for {len(labels)} cells")
        return
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        staged = Path(tmp) / "observed"
        staged.mkdir()
        build(staged, labels)
        staged.rename(OUT)


if __name__ == "__main__":
    main()
