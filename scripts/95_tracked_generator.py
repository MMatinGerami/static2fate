"""Issue next-observation generator comparisons for crops known to contain a tracked peripheral neighbor."""

import argparse
import importlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from static2fate.forecast import DATA, history_features, linear_model
from static2fate.generator_motion import CENTRAL, CROP, STRIDE, neighbor_velocity, peripheral_motion
from static2fate.latent import load_autoencoder

base = importlib.import_module("92_generator_motion")
WORK = base.WORK / "tracked"
METHODS = ["original", "tracked", "reversed", "image"]
SEED = 43
CUTOFF = 5


def eligible_neighbors(table, names):
    def positions(frame):
        return table[table.frame.eq(frame)].set_index("particle")[["y", "x"]].sort_index()

    prev, now = positions(CUTOFF), positions(CUTOFF + 1)
    common = now.index.intersection(prev.index)
    now, prev = now.loc[common], prev.loc[common]
    candidates = {}
    for name in sorted(names):
        key = int(name.rsplit("_", 1)[1])
        if key not in common:
            continue
        coords = now.to_numpy() - np.rint(now.loc[key].to_numpy()) + CROP // 2
        keep = ((coords >= 0) & (coords < CROP)).all(1) & ~(
            (coords >= CENTRAL.start) & (coords < CENTRAL.stop)
        ).all(1)
        if keep.any():
            velocity = (now - now.loc[key]) - (prev - prev.loc[key])
            candidates[name] = (common.to_numpy()[keep], coords[keep], velocity.to_numpy()[keep])
    return candidates


def design(data):
    ids, fields, _ = base.recipients(data["track"])
    names = data["track"]
    chosen = {}
    for field in sorted(set(fields[ids])):
        table = pd.read_parquet(
            DATA.parent / "tracks" / (field + ".parquet"),
            columns=["particle", "frame", "y", "x"],
            filters=[("frame", ">=", CUTOFF), ("frame", "<=", CUTOFF + 1)],
        )
        candidates = eligible_neighbors(table, np.setdiff1d(names[fields == field], names[ids]))
        selected = np.random.default_rng(SEED).choice(sorted(candidates), 2, replace=False)
        chosen.update({name: candidates[name] for name in sorted(selected)})
    selected = np.flatnonzero(np.isin(names, list(chosen)))
    features = np.c_[history_features(data["hand"], CUTOFF), np.log1p(data["dose"])]
    train = ~np.char.startswith(names, "E")
    model = linear_model(features[train], data["fate"][train])
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    prob = model.predict_proba(features[selected])
    q = np.random.default_rng(SEED).random((len(selected), base.DRAWS))
    fates = (q[:, :, None] > prob.cumsum(axis=1)[:, None, :]).sum(axis=2).clip(0, 2)
    rng = torch.Generator().manual_seed(SEED)
    draws = {
        idx: (fate, torch.randn(base.DRAWS, len(base.FUTURE), 4, 32, 32, generator=rng))
        for idx, fate in zip(selected, fates, strict=True)
    }
    return selected, fields, chosen, draws


def run(device, requested):
    torch.set_num_threads(1)
    with np.load(DATA / "cohort.npz") as data:
        names = data["track"]
        selected, fields, chosen, draws = design(data)
    desired = sorted(set(fields[selected])) if requested is None else list(dict.fromkeys(requested))
    if not set(desired) <= set(fields[selected]):
        raise ValueError("unrecognized held-out field")
    images = np.load(DATA / "pixels.npy", mmap_mode="r")
    checkpoint = base.base.CHECKPOINT
    cfg = json.loads((checkpoint / "run.json").read_text())
    ae, std, _ = load_autoencoder(checkpoint / "ae", device)
    model = base.base.make_model(cfg, device, 1, checkpoint)
    model.neighbor.load_state_dict(torch.load(base.ADAPTER, map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    meta = base.checkpoint_metadata(checkpoint, base.ADAPTER, device, methods=METHODS, seed=SEED)
    directory = WORK / device
    directory.mkdir(exist_ok=True, parents=True)
    for field in desired:
        blocks, classes = [], []
        which = selected[fields[selected] == field]
        for idx in which:
            _, coords, velocity = chosen[names[idx]]
            measured, taper = neighbor_velocity(coords, velocity)
            image = peripheral_motion(images[idx, CUTOFF - 1, 0], images[idx, CUTOFF, 0]) * taper
            fate, noise = draws[idx]
            block = base.generate(
                model,
                ae,
                std,
                images[idx, CUTOFF],
                fate,
                noise,
                device,
                CUTOFF,
                [None, measured / STRIDE, -measured / STRIDE, image],
                first_only=True,
            )
            blocks.append(block[:, :, 0])
            classes.append(fate)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp) / (field + ".npz")
            np.savez(path, track=names[which], clips=np.stack(blocks), fates=np.stack(classes), metadata=meta)
            path.replace(directory / path.name)
        print(f"{field}: {len(which)} neighbor-positive crops", flush=True)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    cmd.add_argument("--fields", nargs="+")
    args = cmd.parse_args()
    run(args.device, args.fields)
