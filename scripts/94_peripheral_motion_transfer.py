"""Test whether local image motion predicts relative neighbor trajectories at unused HeLa doses."""

import importlib
from itertools import product

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control

from static2fate.forecast import DATA, ROOT
from static2fate.generator_motion import CENTRAL, CROP, STRIDE, displacement_at

TABLE = ROOT / "results/tables"
METHODS = ["fixed", "motion", "reversed", "tracked"]
HORIZONS = [-0.5, 0.5, 1.0, 4.0]


def acquisitions(field):
    root = ROOT / "data/raw/images"
    first = tifffile.imread(root / (field + "_T0001_Z0001_C01.tif"))
    low, high = np.percentile(first, [0.5, 99.8])
    if not high > low:
        raise ValueError(f"{field}: constant opening fluorescence")
    padded = []
    for frame in [4, 5]:
        im = tifffile.imread(root / (field + f"_T{frame:04d}_Z0001_C01.tif"))
        # Exactly the first-image scaling and crop padding used in script 49.
        img = np.clip((im.astype(np.float32) - low) * 255 / (high - low), 0, 255).astype(np.uint8)
        padded.append(np.pad(img, CROP // 2))
    return padded


def field_forecasts(table, previous, current):
    """Issue directed focal/neighbor forecasts without referencing positions beyond frame five."""
    prefix = table[table.frame.le(5)]
    now = prefix.loc[prefix.frame.eq(5)].set_index("particle")[["y", "x"]]
    past = prefix.loc[prefix.frame.eq(4)].set_index("particle")[["y", "x"]]
    order = now.index.intersection(past.index)
    focus = order.intersection(prefix.loc[prefix.frame.eq(1), "particle"])
    if order.empty or focus.empty:
        return empty_forecasts(), len(focus)
    positions = now.loc[order].to_numpy()
    older = past.loc[order].to_numpy()
    tree = cKDTree(positions)
    rows = []
    for i in order.get_indexer(focus):
        near = np.asarray(tree.query_ball_point(positions[i], CROP // 2 + 1, p=np.inf), dtype=int)
        cy, cx = np.rint(positions[i]).astype(int)
        py, px = np.rint(older[i]).astype(int)
        coord = positions[near] - [cy, cx] + CROP // 2
        keep = ((coord >= 0) & (coord < CROP)).all(1) & ~(
            (coord >= CENTRAL.start) & (coord < CENTRAL.stop)
        ).all(1)
        if not keep.any():
            continue
        peers = near[keep]
        occupied, inverse = np.unique((coord[keep] // STRIDE).astype(int), axis=0, return_inverse=True)
        measured = (
            STRIDE
            * displacement_at(
                previous[py : py + CROP, px : px + CROP],
                current[cy : cy + CROP, cx : cx + CROP],
                occupied * STRIDE + STRIDE // 2,
            )[inverse]
        )
        rel = positions[peers] - positions[i]
        last = rel - (older[peers] - older[i])
        rows.append(
            pd.DataFrame(
                dict(
                    focal=order[i],
                    neighbor=order[peers],
                    rel_y=rel[:, 0],
                    rel_x=rel[:, 1],
                    dy=measured[:, 0],
                    dx=measured[:, 1],
                    last_y=last[:, 0],
                    last_x=last[:, 1],
                )
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else empty_forecasts(), len(focus)


def empty_forecasts():
    return pd.DataFrame(
        columns=["focal", "neighbor", "rel_y", "rel_x", "dy", "dx", "last_y", "last_x"], dtype=float
    )


def judge(issued, table, n_focal):
    errors, coverage = [], []
    current = issued[["rel_y", "rel_x"]].to_numpy()
    estimated = issued[["dy", "dx"]].to_numpy()
    last = issued[["last_y", "last_x"]].to_numpy()
    methods = dict(
        fixed=np.zeros_like(estimated),
        motion=estimated,
        reversed=-estimated,
        tracked=np.clip(last, -STRIDE, STRIDE),
    )
    for h in HORIZONS:
        if h < 0:
            displacement = last
        else:
            later = table.loc[table.frame.eq(5 + int(h * 2))].set_index("particle")[["y", "x"]]
            displacement = (
                later.reindex(issued.neighbor).to_numpy() - later.reindex(issued.focal).to_numpy() - current
            )
        reached = np.isfinite(displacement).all(axis=1)
        coverage.append(
            dict(
                hours=h,
                baseline_focals=n_focal,
                paired_focals=issued.focal.nunique(),
                issued=len(issued),
                reached=reached.sum(),
                reached_focals=issued.focal[reached].nunique(),
            )
        )
        if reached.any():
            for method, motion in methods.items():
                err = np.linalg.norm(displacement[reached] - abs(2 * h) * motion[reached], axis=1)
                by_cell = pd.Series(err, index=issued.focal[reached]).groupby(level=0).mean()
                errors.append(
                    dict(hours=h, method=method, pairs=len(err), focals=len(by_cell), distance=by_cell.mean())
                )
    return errors, coverage


def well_contrasts(fields):
    wells = fields.groupby(["dose", "well", "hours", "method"], as_index=False).agg(
        distance=("distance", "mean"),
        pairs=("pairs", "sum"),
        focals=("focals", "sum"),
        fields=("field", "nunique"),
    )
    rows = []
    for h, g in wells.groupby("hours"):
        wide = g.pivot(index=["dose", "well"], columns="method", values="distance").sort_index()
        for a, b in [("motion", "fixed"), ("tracked", "fixed"), ("motion", "reversed")]:
            delta = wide[a] - wide[b]
            rng = np.random.default_rng(42)
            boot = np.zeros(2000)
            for _, group in delta.groupby(level="dose"):
                x = group.to_numpy()
                draw = rng.integers(len(x), size=(len(boot), len(x)))
                boot += x[draw].sum(axis=1)
            lo, hi = np.percentile(boot / len(delta), [2.5, 97.5])
            primary = h == 0.5 and b == "fixed"
            p = np.nan
            if primary:
                signs = np.asarray(list(product([-1, 1], repeat=len(delta))))
                p = (np.abs(signs @ delta.to_numpy() / len(delta)) >= abs(delta.mean()) - 1e-12).mean()
            counts = g[g.method.eq(a)]
            rows.append(
                dict(
                    hours=h,
                    a=a,
                    b=b,
                    wells=len(delta),
                    fields=counts.fields.sum(),
                    focals=counts.focals.sum(),
                    pairs=counts.pairs.sum(),
                    a_mean=wide[a].mean(),
                    b_mean=wide[b].mean(),
                    delta=delta.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    primary=primary,
                    p=p,
                )
            )
    frame = pd.DataFrame(rows)
    primary = frame.primary
    if primary.sum() != 2:
        raise ValueError("the two primary motion tests require observed trajectories")
    frame.loc[primary, "q_by"] = false_discovery_control(frame.loc[primary, "p"], method="by")
    return wells, frame


def main():
    plate = pd.read_csv(importlib.import_module("02_fate_table").PLATEMAP).set_index("well").dose
    with np.load(DATA / "cohort.npz") as data:
        train = np.unique(data["dose"])
    test = plate[~plate.isin(train) & plate.gt(0)]
    if len(test) != 15:
        raise ValueError("expected the fifteen held-out treated wells")
    rows, counts = [], []
    for well, dose in test.sort_index().items():
        for path in sorted((DATA.parent / "tracks").glob(well + "_*.parquet")):
            table = pd.read_parquet(path, columns=["particle", "frame", "y", "x"])
            if table.duplicated(["particle", "frame"]).any():
                raise ValueError("duplicate particle/time")
            previous, current = acquisitions(path.stem)
            issued, n = field_forecasts(table[table.frame.le(5)], previous, current)
            error, coverage = judge(issued, table, n)
            tag = dict(well=well, dose=dose, field=path.stem)
            rows.extend(dict(**tag, **r) for r in error)
            counts.extend(dict(**tag, **r) for r in coverage)
    fields = pd.DataFrame(rows)
    if set(fields.loc[fields.hours.eq(0.5), "well"]) != set(test.index):
        raise ValueError("the primary half-hour comparison requires all fifteen test wells")
    wells, effects = well_contrasts(fields)
    for name, t in [
        ("fields", fields),
        ("wells", wells),
        ("effects", effects),
        ("coverage", pd.DataFrame(counts)),
    ]:
        t.to_csv(TABLE / ("peripheral_motion_" + name + ".csv"), index=False)


if __name__ == "__main__":
    main()
