"""Issue paired videos using the last observed local motion, its reverse, or the native attention prior."""

import argparse
import hashlib
import importlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from static2fate.forecast import DATA, OUT, history_features, linear_model
from static2fate.generator_motion import peripheral_motion
from static2fate.latent import decode, encode, load_autoencoder, uint8_to_float
from static2fate.video import sample_video

base = importlib.import_module("51_observed_video")
WORK = OUT / "generator_motion"
ADAPTER = OUT / "video_neighbors_seed4/adapter.pt"
METHODS = ("original", "motion", "reversed")
CUTOFF = 4
FUTURE = np.arange(6, 13)
DRAWS = 2
STEPS = 20
SEED = 4


def recipients(names):
    fields = np.asarray([t.rsplit("_", 1)[0] for t in names])
    held = np.char.startswith(names, "E")
    prior = base.select_fields(names, held, 6, SEED)
    ids = []
    for field in np.unique(fields[prior]):
        group = prior[fields[prior] == field]
        order = group[np.argsort(names[group])]
        ids.extend(np.random.default_rng(42).choice(order, 3, replace=False))
    ids = np.sort(ids)
    if len(ids) != 36 or len(np.unique(fields[ids])) != 12:
        raise ValueError("the original 12 held-out fields are required")
    return ids, fields, prior


def design(data):
    ids, fields, prior = recipients(data["track"])
    held = np.char.startswith(data["track"], "E")
    # Use the same class quantiles and CPU-generated noise as the original 72-cell experiment.
    features = np.c_[history_features(data["hand"], CUTOFF), np.log1p(data["dose"])]
    clf = linear_model(features[~held], data["fate"][~held])
    np.testing.assert_array_equal(clf.classes_, [0, 1, 2])
    prob = clf.predict_proba(features[prior])
    q = np.random.default_rng(SEED).random((len(prior), DRAWS))
    fates = (q[..., None] > prob.cumsum(axis=1)[:, None, :]).sum(axis=2).clip(0, 2)
    rng = torch.Generator().manual_seed(SEED)
    selected = set(ids)
    inputs = {}
    for idx, sampled in zip(prior, fates, strict=True):
        noise = torch.randn(DRAWS, len(FUTURE), 4, 32, 32, generator=rng)
        if idx in selected:
            inputs[idx] = sampled, noise
    return ids, fields, inputs


def checkpoint_metadata(checkpoint, adapter, device, *, methods=METHODS, seed=SEED):
    paths = [
        checkpoint / "model.pt",
        checkpoint / "run.json",
        checkpoint / "ae/model.pt",
        checkpoint / "ae/run.json",
        adapter,
    ]
    digests = []
    for path in paths:
        with path.open("rb") as stream:
            digests.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return json.dumps(
        dict(
            sha256=digests,
            methods=methods,
            device=str(device),
            torch=str(torch.__version__),
            seed=seed,
            steps=STEPS,
            draws=DRAWS,
        ),
        sort_keys=True,
    )


def issue_cell(model, ae, std, previous, latest, fates, noise, device):
    motion = peripheral_motion(previous[0], latest[0])
    clips = generate(model, ae, std, latest, fates, noise, device, CUTOFF, [None, motion, -motion])
    return clips, motion


@torch.inference_mode()
def generate(model, ae, std, latest, fates, noise, device, cutoff, shifts, *, first_only=False):
    """Use one measured context and the same fate/noise draw under each precomputed attention prior."""
    shifts = [None if s is None else torch.from_numpy(s[None]).to(device) for s in shifts]
    code = encode(ae, uint8_to_float(torch.from_numpy(latest.copy())[None]), std, batch=1).to(device)
    cf = torch.tensor([cutoff], device=device)
    frames = torch.as_tensor(FUTURE[None], device=device)
    clips = np.empty((len(shifts), DRAWS, 1 if first_only else len(FUTURE), *latest.shape), dtype=np.float32)
    for d, (fate, z) in enumerate(zip(fates, noise, strict=True)):
        for m, shift in enumerate(shifts):
            latent = sample_video(
                model,
                frames,
                torch.tensor([int(fate)], device=device),
                code,
                cf,
                steps=STEPS,
                x0=z[None].to(device),
                clamp=False,
                neighbor_motion=shift,
            )
            clips[m, d] = decode(ae, latent[0, :1] if first_only else latent[0], std, batch=4).numpy()
    if not np.isfinite(clips).all():
        raise ValueError("nonfinite generated video")
    return clips


def run(device, requested, checkpoint, adapter):
    torch.set_num_threads(1)
    cfg = json.loads((checkpoint / "run.json").read_text())
    if cfg["clip"] != FUTURE.tolist() or cfg["fates"] != 3 or cfg["z"] != 4:
        raise ValueError("expected the frozen three-class 3–6 h video checkpoint")
    with np.load(DATA / "cohort.npz") as data:
        names = data["track"]
        ids, fields, inputs = design(data)
    valid = set(fields[ids])
    chosen = sorted(valid) if requested is None else list(dict.fromkeys(requested))
    if not set(chosen) <= valid:
        raise ValueError("unknown held-out field")
    pixels = np.load(DATA / "pixels.npy", mmap_mode="r")
    ae, std, _ = load_autoencoder(checkpoint / "ae", device)
    model = base.make_model(cfg, device, 1, checkpoint)
    model.neighbor.load_state_dict(torch.load(adapter, map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    meta = checkpoint_metadata(checkpoint, adapter, device)
    directory = WORK / device
    directory.mkdir(exist_ok=True, parents=True)
    for field in chosen:
        which = ids[fields[ids] == field]
        blocks, motions, classes = [], [], []
        for idx in which:
            fates, noise = inputs[idx]
            block, motion = issue_cell(
                model, ae, std, pixels[idx, CUTOFF - 1], pixels[idx, CUTOFF], fates, noise, device
            )
            blocks.append(block)
            motions.append(motion)
            classes.append(fates)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp) / (field + ".npz")
            np.savez(
                path,
                track=names[which],
                clips=np.stack(blocks),
                flow=np.stack(motions),
                fates=np.stack(classes),
                metadata=meta,
            )
            path.replace(directory / path.name)
        print(f"{field}: {len(which)} cells, {DRAWS} draws, {len(METHODS)} conditions.", flush=True)
        if device == "mps":
            print(
                f"MPS driver allocations: {torch.mps.driver_allocated_memory() / 2**20:.0f} MiB", flush=True
            )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--device", choices=["mps", "cuda", "cpu"], default="cpu")
    cmd.add_argument("--fields", nargs="+", help="subset of the twelve held-out fields")
    cmd.add_argument("--checkpoint", type=Path, default=base.CHECKPOINT)
    cmd.add_argument("--adapter", type=Path, default=ADAPTER)
    args = cmd.parse_args()
    run(args.device, args.fields, args.checkpoint, args.adapter)
