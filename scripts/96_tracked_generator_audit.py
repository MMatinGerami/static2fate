"""Score half-hour forecasts on the initial neighbor region and on measured target positions."""

import argparse
import importlib
import json

import numpy as np
import pandas as pd
import tifffile
from scipy.stats import false_discovery_control

from static2fate.forecast import DATA, ROOT
from static2fate.generator_motion import CENTRAL, CROP, move_latest

study = importlib.import_module("95_tracked_generator")
audit = importlib.import_module("93_generator_motion_audit")
METHODS = [*study.METHODS, "copy", "moved_copy"]


def neighbor_mask(centers):
    y, x = np.ogrid[:CROP, :CROP]
    keep = np.zeros((CROP, CROP), dtype=bool)
    for cy, cx in np.rint(centers).astype(int):
        keep |= (np.abs(y - cy) <= 8) & (np.abs(x - cx) <= 8)
    keep[CENTRAL, CENTRAL] = False
    return keep


def collect(directory, device):
    with np.load(DATA / "cohort.npz") as data:
        names = data["track"]
        indices, fields, chosen, inputs = study.design(data)
    expected = study.base.checkpoint_metadata(
        study.base.base.CHECKPOINT, study.base.ADAPTER, device, methods=study.METHODS, seed=study.SEED
    )
    pixels = np.load(DATA / "pixels.npy", mmap_mode="r")
    rows, counts = [], []
    for field in sorted(set(fields[indices])):
        table = pd.read_parquet(
            DATA.parent / "tracks" / (field + ".parquet"), columns=["particle", "frame", "y", "x"]
        )
        target_pos = table.loc[table.frame.eq(7)].set_index("particle")[["y", "x"]]
        shape_path = ROOT / "data/raw/images" / (field + "_T0001_Z0001_C01.tif")
        with tifffile.TiffFile(shape_path) as f:
            shape = f.pages[0].shape
        which = indices[fields[indices] == field]
        with np.load(directory / (field + ".npz")) as stored:
            if json.loads(stored["metadata"].item()) != json.loads(expected):
                raise ValueError(f"{field}: different weights or sampling settings")
            np.testing.assert_array_equal(stored["track"], names[which])
            clips, classes = stored["clips"], stored["fates"]
        for j, idx in enumerate(which):
            np.testing.assert_array_equal(classes[j], inputs[idx][0])
            track = str(names[idx])
            key = int(track.rsplit("_", 1)[1])
            neighbors, coords, velocity = chosen[track]
            center = (
                table.loc[table.particle.eq(key) & table.frame.le(7)]
                .sort_values("frame")[["y", "x"]]
                .iloc[-1]
                .to_numpy()
            )
            outer, _ = audit.support(center, shape)
            moved = target_pos.reindex(neighbors).dropna().to_numpy() - np.rint(center) + CROP // 2
            inside = ((moved >= 0) & (moved < CROP)).all(1) & ~(
                (moved >= CENTRAL.start) & (moved < CENTRAL.stop)
            ).all(1)
            visible = moved[inside] if key in target_pos.index else np.empty((0, 2))
            masks = dict(
                issue_region=outer & neighbor_mask(coords),
                target_region=outer & neighbor_mask(visible),
                periphery=outer,
            )
            if not masks["issue_region"].any():
                raise ValueError("the primary region has no valid target pixels")
            latest = pixels[idx, study.CUTOFF]
            direct = move_latest(latest, coords, velocity)
            actual = pixels[idx, 6]
            tag = dict(well=field.split("_")[0], field=field, track=track)
            counts.append(
                dict(
                    **tag,
                    issue_neighbors=len(coords),
                    target_neighbors=len(visible),
                    **{k + "_pixels": mask.sum() for k, mask in masks.items()},
                )
            )
            for d in range(study.base.DRAWS):
                generated = (clips[j, :, d] + 1) * 127.5
                forecasts = [*generated, latest.astype(np.float32), direct]
                for method, pred in zip(METHODS, forecasts, strict=True):
                    for region, mask in masks.items():
                        if mask.any():
                            err = np.abs(pred - actual)[:, mask].mean()
                            change = np.abs(pred - generated[0])[:, mask].mean()
                            rows.append(
                                dict(**tag, region=region, method=method, draw=d, mae=err, change=change)
                            )
    return pd.DataFrame(rows), pd.DataFrame(counts)


def main(device):
    directory = study.WORK / device
    cells, counts = collect(directory, device)
    cells.to_parquet(directory / "errors.parquet", index=False)
    cells = cells.groupby(["well", "field", "track", "region", "method"], as_index=False)[
        ["mae", "change"]
    ].mean()
    fields = cells.groupby(["well", "field", "region", "method"], as_index=False).agg(
        cells=("track", "size"), mae=("mae", "mean"), change=("change", "mean")
    )
    rows = []
    for region, g in fields.groupby("region"):
        scores = g.pivot(index=["well", "field"], columns="method", values="mae")
        for a, b in [
            ("tracked", "original"),
            ("tracked", "reversed"),
            ("tracked", "image"),
            ("tracked", "copy"),
            ("moved_copy", "copy"),
        ]:
            primary = region == "issue_region" and a == "tracked" and b in ["original", "reversed"]
            rows.append(
                dict(
                    region=region,
                    a=a,
                    b=b,
                    primary=primary,
                    cells=g.loc[g.method.eq(a), "cells"].sum(),
                    **audit.paired_fields(scores[a], scores[b], primary=primary),
                )
            )
    effects = pd.DataFrame(rows)
    p = effects.primary
    if p.sum() != 2:
        raise ValueError("expected two primary direction comparisons")
    effects.loc[p, "q_by"] = false_discovery_control(effects.loc[p, "p"], method="by")
    for name, data in [("fields", fields), ("effects", effects), ("coverage", counts)]:
        data.to_csv(audit.TABLE / ("tracked_generator_" + name + ".csv"), index=False)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    main(cmd.parse_args().device)
