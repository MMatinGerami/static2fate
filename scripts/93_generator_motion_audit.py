"""Score frozen generated videos against later measured crops and evaluate neighbor-motion persistence."""

import argparse
import importlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.stats import false_discovery_control

from static2fate.forecast import DATA, ROOT
from static2fate.generator_motion import CENTRAL, CROP, STRIDE

study = importlib.import_module("92_generator_motion")
TABLE = ROOT / "results/tables"
METHODS = [*study.METHODS, "copy"]
METRICS = ["peripheral_mae", "central_mae", "peripheral_hoechst_mae", "peripheral_change"]


def support(center, shape):
    """Valid target coordinates after cropping and zero padding, separately for both regions."""
    y, x = np.ogrid[:CROP, :CROP]
    cy, cx = np.rint(center).astype(int) - CROP // 2
    valid = (cy + y >= 0) & (cy + y < shape[0]) & (cx + x >= 0) & (cx + x < shape[1])
    middle = np.zeros((CROP, CROP), dtype=bool)
    middle[CENTRAL, CENTRAL] = True
    return valid & ~middle, valid & middle


def image_metrics(truth, predicted, original, peripheral, central):
    error = np.abs(predicted - truth)
    return dict(
        peripheral_mae=error[:, peripheral].mean(),
        central_mae=error[:, central].mean(),
        peripheral_hoechst_mae=error[0, peripheral].mean(),
        peripheral_change=np.abs(predicted - original)[:, peripheral].mean(),
    )


def motion_diagnostic(table, particle, flow):
    """Select neighbors at hour two, then join their later positions strictly for evaluation."""
    current = study.CUTOFF + 1  # Track tables number the opening observation one.

    def positions(frame):
        return table.loc[table.frame.eq(frame)].set_index("particle")[["y", "x"]]

    now, prev = positions(current), positions(current - 1)
    if particle not in now.index:
        return [], [dict(hours=h, available=0, reached=0, previous_and_reached=0) for h in [0.5, 1.0, 4.0]]
    focal = now.loc[particle]
    relative = now - focal
    in_crop = now.to_numpy() - np.rint(focal.to_numpy()) + CROP // 2
    inside = ((in_crop >= 0) & (in_crop < CROP)).all(axis=1)
    peripheral = ~((in_crop >= CENTRAL.start) & (in_crop < CENTRAL.stop)).all(axis=1)
    keep = inside & peripheral
    current_pos = relative.loc[keep]
    grid = (in_crop[keep] // STRIDE).astype(int)
    movement = flow[:, grid[:, 0], grid[:, 1]].T * STRIDE
    if particle in prev.index:
        last = prev.reindex(current_pos.index) - prev.loc[particle]
        tracked = (current_pos - last).clip(-STRIDE, STRIDE).to_numpy()
    else:
        tracked = np.full_like(movement, np.nan)
    results, coverage = [], []
    for steps in [1, 2, 8]:
        later = positions(current + steps)
        disp = (
            (later.reindex(current_pos.index) - later.loc[particle] - current_pos).to_numpy()
            if particle in later.index
            else np.full_like(movement, np.nan)
        )
        seen = np.isfinite(disp).all(axis=1)
        matched = seen & np.isfinite(tracked).all(axis=1)
        coverage.append(
            dict(hours=steps / 2, available=len(disp), reached=seen.sum(), previous_and_reached=matched.sum())
        )
        for cohort, mask in [("all_reached", seen), ("previous_and_reached", matched)]:
            if not mask.any():
                continue
            methods = dict(fixed=np.zeros_like(movement), motion=movement, reversed=-movement)
            if cohort == "previous_and_reached":
                methods["tracked"] = tracked
            for name, v in methods.items():
                err = np.linalg.norm(disp[mask] - steps * v[mask], axis=1)
                results.append(
                    dict(
                        hours=steps / 2,
                        cohort=cohort,
                        method=name,
                        neighbor_pairs=mask.sum(),
                        distance=err.mean(),
                    )
                )
    return results, coverage


def equal_well(values):
    return values.groupby(level="well").mean().mean()


def paired_fields(a, b, *, primary=False):
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna().sort_index()
    if df.empty:
        return dict(
            a_mean=np.nan,
            b_mean=np.nan,
            delta=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            fields=0,
            wells=0,
            p=np.nan,
        )
    delta = df.a - df.b
    rng = np.random.default_rng(42)
    boot = []
    for _, g in delta.groupby(level="well"):
        draws = rng.integers(len(g), size=(2000, len(g)))
        boot.append(g.to_numpy()[draws].mean(axis=1))
    mean = equal_well(delta)
    low, high = np.percentile(np.mean(boot, axis=0), [2.5, 97.5])
    p = np.nan
    if primary:
        if len(delta) != 12 or len(boot) != 4:
            raise ValueError("all twelve fields required for the primary tests")
        n = delta.groupby(level="well").transform("size")
        weights = (delta / (len(boot) * n)).to_numpy()
        signs = np.asarray(list(product([-1, 1], repeat=len(delta))))
        p = np.mean(np.abs(signs @ weights) >= abs(mean) - 1e-12)
    return dict(
        a_mean=equal_well(df.a),
        b_mean=equal_well(df.b),
        delta=mean,
        ci_low=low,
        ci_high=high,
        fields=len(delta),
        wells=len(boot),
        p=p,
    )


def collect(directory, device, checkpoint, adapter):
    with np.load(DATA / "cohort.npz") as data:
        names = data["track"]
        ids, fields, inputs = study.design(data)
    expected = study.checkpoint_metadata(checkpoint, adapter, device)
    images = np.load(DATA / "pixels.npy", mmap_mode="r")
    metrics, neighbors, coverage, flows = [], [], [], []
    for field in sorted(set(fields[ids])):
        table = pd.read_parquet(
            DATA.parent / "tracks" / (field + ".parquet"), columns=["particle", "frame", "y", "x"]
        )
        if table.duplicated(["particle", "frame"]).any():
            raise ValueError("duplicate particle/time")
        raw = ROOT / "data/raw/images" / (field + "_T0001_Z0001_C01.tif")
        with tifffile.TiffFile(raw) as tif:
            shape = tif.pages[0].shape
        which = ids[fields[ids] == field]
        with np.load(directory / (field + ".npz")) as stored:
            if json.loads(stored["metadata"].item()) != json.loads(expected):
                raise ValueError(f"{field}: different weights, device or sampling settings")
            np.testing.assert_array_equal(stored["track"], names[which])
            clips, flow, classes = stored["clips"], stored["flow"], stored["fates"]
        for j, idx in enumerate(which):
            np.testing.assert_array_equal(classes[j], inputs[idx][0])
            track = str(names[idx])
            particle = int(track.rsplit("_", 1)[1])
            tag = dict(track=track, field=field, well=field.split("_")[0])
            center = (
                table[table.particle.eq(particle)]
                .set_index("frame")[["y", "x"]]
                .reindex(range(1, 14))
                .ffill()
            )
            if center.isna().any().any():
                raise ValueError("missing opening position")
            speed = np.linalg.norm(flow[j], axis=0)
            outer = np.ones(speed.shape, dtype=bool)
            outer[
                CENTRAL.start // STRIDE : CENTRAL.stop // STRIDE,
                CENTRAL.start // STRIDE : CENTRAL.stop // STRIDE,
            ] = False
            flows.append(
                dict(
                    **tag,
                    nonzero_fraction=(speed[outer] > 0).mean(),
                    mean_shift_pixels=speed[outer].mean() * STRIDE,
                )
            )
            past = images[idx, study.CUTOFF].astype(float)
            for k, frame in enumerate(study.FUTURE):
                target = images[idx, frame]
                peripheral, central = support(center.loc[frame + 1].to_numpy(), shape)
                for d in range(study.DRAWS):
                    generated = (clips[j, :, d, k] + 1) * 127.5
                    for method, prediction in zip(METHODS, [*generated, past], strict=True):
                        metrics.append(
                            dict(
                                **tag,
                                method=method,
                                draw=d,
                                hours=frame / 2,
                                **image_metrics(target, prediction, generated[0], peripheral, central),
                            )
                        )
            diag, count = motion_diagnostic(table, particle, flow[j])
            neighbors.extend(dict(**tag, **row) for row in diag)
            coverage.extend(dict(**tag, **row) for row in count)
    return [pd.DataFrame(rows) for rows in [metrics, neighbors, coverage, flows]]


def image_tables(raw):
    unit = ["well", "field", "track", "method"]
    per_time = raw.groupby([*unit, "hours"], as_index=False)[METRICS].mean()
    all_times = per_time.groupby(unit, as_index=False)[METRICS].mean().assign(hours=0.0)
    field = (
        pd.concat([per_time, all_times])
        .groupby(["well", "field", "method", "hours"], as_index=False)[METRICS]
        .mean()
    )
    rows = []
    for hour, g in field.groupby("hours"):
        for metric in METRICS:
            wide = g.pivot(index=["well", "field"], columns="method", values=metric)
            for a, b in [
                ("motion", "original"),
                ("motion", "reversed"),
                ("motion", "copy"),
                ("original", "copy"),
            ]:
                primary = hour == 0 and metric == "peripheral_mae" and b in ["original", "reversed"]
                rows.append(
                    dict(
                        hours=hour,
                        metric=metric,
                        a=a,
                        b=b,
                        primary=primary,
                        **paired_fields(wide[a], wide[b], primary=primary),
                    )
                )
    effects = pd.DataFrame(rows)
    primary = effects.primary
    if primary.sum() != 2:
        raise ValueError("expected two primary tests")
    effects.loc[primary, "q_by"] = false_discovery_control(effects.loc[primary, "p"], method="by")
    return field, effects


def diagnostic_tables(cells, coverage):
    sites = cells.groupby(["well", "field", "hours", "cohort", "method"], as_index=False).agg(
        cells=("track", "size"), pairs=("neighbor_pairs", "sum"), distance=("distance", "mean")
    )
    rows = []
    for (hour, cohort), g in sites.groupby(["hours", "cohort"]):
        wide = g.pivot(index=["well", "field"], columns="method", values="distance")
        for a, b in [("motion", "fixed"), ("motion", "reversed")] + (
            [("tracked", "fixed")] if "tracked" in wide else []
        ):
            counts = g[g.method.eq(a)]
            rows.append(
                dict(
                    hours=hour,
                    cohort=cohort,
                    a=a,
                    b=b,
                    cells=counts.cells.sum(),
                    pairs=counts.pairs.sum(),
                    **paired_fields(wide[a], wide[b]),
                )
            )
    totals = coverage.groupby(["well", "field", "hours"], as_index=False)[
        ["available", "reached", "previous_and_reached"]
    ].sum()
    return pd.DataFrame(rows), totals


def main(device, checkpoint, adapter):
    directory = study.WORK / device
    raw, cells, coverage, flows = collect(directory, device, checkpoint, adapter)
    for name, frame in [("image_errors", raw), ("neighbor_errors", cells)]:
        frame.to_parquet(directory / (name + ".parquet"), index=False)
    field, effects = image_tables(raw)
    diag, counts = diagnostic_tables(cells, coverage)
    for name, frame in [
        ("fields", field),
        ("effects", effects),
        ("neighbor_errors", diag),
        ("neighbor_coverage", counts),
        (
            "observed_flow",
            flows.groupby(["well", "field"], as_index=False)[
                ["nonzero_fraction", "mean_shift_pixels"]
            ].mean(),
        ),
    ]:
        frame.to_csv(TABLE / ("generator_motion_" + name + ".csv"), index=False)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    cmd.add_argument("--checkpoint", type=Path, default=study.base.CHECKPOINT)
    cmd.add_argument("--adapter", type=Path, default=study.ADAPTER)
    args = cmd.parse_args()
    main(args.device, args.checkpoint, args.adapter)
