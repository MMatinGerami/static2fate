"""Evaluate the pretrained clip model under sequential real observations; fit motion ablations.

Rows C/D supply all training information; select a reproducible equal-size sample per test
field without looking at fate. Common noise and fate quantiles across cutoffs and variants.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from static2fate.display import model_rgb
from static2fate.evaluate import rank_of_own
from static2fate.features import crop_features
from static2fate.forecast import DATA, OUT, ROOT, history_features, linear_model
from static2fate.latent import PrefixContext, decode, encode, load_autoencoder, uint8_to_float
from static2fate.video import VideoUNet, sample_video, video_flow_loss

CHECKPOINT = ROOT / "results/kaggle/lat_video_fate3"


def select_fields(tracks, mask, per_field, seed):
    rng = np.random.default_rng(seed)
    fields = np.asarray([t.rsplit("_", 1)[0] for t in tracks])
    parts = []
    for field in np.unique(fields[mask]):
        idx = np.flatnonzero(mask & (fields == field))
        parts.append(rng.choice(idx, min(len(idx), per_field), replace=False))
    return np.sort(np.concatenate(parts))


def make_model(cfg, device, radius, checkpoint):
    model = VideoUNet(ch=cfg["ch"], in_ch=cfg["z"], n_fates=cfg["fates"], neighbor_radius=radius)
    state = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or any(not k.startswith("neighbor.") for k in missing):
        raise ValueError(f"unexpected checkpoint keys: {missing}, {extra}")
    return model.to(device).eval()


def fit_adapter(model, prefix, ae, std, pixels, data, args):
    tr = select_fields(data["track"], ~np.char.startswith(data["track"], "E"), args.train_per_field, args.seed)
    codes = []
    for ids in np.array_split(tr, (len(tr) + 7) // 8):
        x = uint8_to_float(torch.from_numpy(pixels[ids])).flatten(0, 1)
        codes.append(encode(ae, x, std, batch=16).reshape(len(ids), 13, 4, 32, 32))
    codes = torch.cat(codes)
    fate = torch.tensor(data["fate"][tr], device=args.device)
    model.requires_grad_(False)
    adapter = model.neighbor if prefix is None else prefix
    adapter.requires_grad_(True)
    optim = torch.optim.AdamW(adapter.parameters(), lr=3e-4)
    torch.manual_seed(args.seed)
    clip = torch.arange(6, 13)
    for _ in range(args.train_steps):
        ix = torch.randint(len(tr), (4,))
        cf = torch.randint(6, (4,))
        target = codes[ix, 6:].to(args.device)
        context = (
            codes[ix, cf].to(args.device)
            if prefix is None
            else prefix(codes[ix, :6].to(args.device), cf.to(args.device))
        )
        loss = video_flow_loss(
            model,
            target,
            clip.expand(4, -1).to(args.device),
            fate[ix.to(args.device)],
            context,
            cf.to(args.device),
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite fine-tuning loss")
        optim.zero_grad()
        loss.backward()
        optim.step()
    return len(tr)


def draw_futures(model, ae, std, frames, code, cutoff, fate, noise, steps):
    """Generate one cell's joint futures using only the supplied context and sampled classes."""
    device, draws = frames.device, len(fate)
    future = sample_video(
        model,
        frames.expand(draws, -1),
        torch.as_tensor(fate, device=device),
        code.expand(draws, -1, -1, -1).to(device),
        torch.full((draws,), cutoff, device=device),
        steps=steps,
        x0=noise,
        clamp=False,
    )
    images = decode(ae, future.flatten(0, 1), std, batch=8)
    return images


def describe(images):
    # Nuclear area in native pixels and log2 green/red ratio in the local ring.
    f = crop_features(images)
    color = np.log2((f[:, 6] + 1 + 1 / 127.5) / (f[:, 8] + 1 + 1 / 127.5))
    # Central 64 px, pooled to 8x8; preserve texture, channel identity, and local position.
    center = images[:, :, 32:96, 32:96].reshape(-1, 3, 8, 8, 8, 8).mean((3, 5))
    return np.c_[f[:, 0], color], center.flatten(1).numpy()


def example_figure(out, examples, clip_frames):
    """First selected track of each well, first sampled future, same noise at every update."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for well, observations in examples.items():
        fig, axes = plt.subplots(len(observations), 5, squeeze=False, figsize=(7.8, 1.7 * len(observations) + 0.8))
        for row, (track, cutoff, actual, generated, truth) in enumerate(observations):
            columns = [actual, *(generated[clip_frames.index(f)] for f in (6, 9, 12)), truth]
            for col, image in enumerate(columns):
                ax = axes[row, col]
                ax.imshow(model_rgb(image))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            axes[row, 0].set_ylabel(f"{cutoff / 2:g} h update")
        for ax, title in zip(
            axes[0], ["Observed", "Forecast 3 h", "Forecast 4.5 h", "Forecast 6 h", "Observed 6 h"], strict=True
        ):
            ax.set_title(title, fontsize=10)
        fig.suptitle(track, fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"forecast_{well}.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="accelerator for the model experiment (default: CUDA)",
    )
    ap.add_argument("--per-field", type=int, default=6)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT,
        help="directory of the three-class pretrained video model and ae/",
    )
    ap.add_argument("--out", type=Path, help="directory for this particular run")
    ap.add_argument("--adapter-weights", type=Path, help="reuse previously fitted weights for this variant")
    ap.add_argument(
        "--variant", choices=["original", "center", "neighbors", "latest", "history"], default="original"
    )
    ap.add_argument("--train-per-field", type=int, default=12)
    ap.add_argument("--train-steps", type=int, default=120)
    ap.add_argument("--cutoffs", type=int, nargs="+", default=[0, 2, 4], choices=range(6))
    args = ap.parse_args()
    if min(args.per_field, args.draws, args.steps, args.train_steps, args.train_per_field) < 1:
        ap.error("sample sizes and step counts must be positive")
    if args.adapter_weights and args.variant == "original":
        ap.error("select an adapter variant when loading adapter weights")
    out = args.out or OUT / f"video_{args.variant}_seed{args.seed}"
    out.mkdir(exist_ok=True, parents=True)
    data = np.load(DATA / "cohort.npz")
    pixels = np.load(DATA / "pixels.npy", mmap_mode="r")
    held = np.char.startswith(data["track"], "E")
    ids = select_fields(data["track"], held, args.per_field, args.seed)
    cfg = json.loads((args.checkpoint / "run.json").read_text())
    if cfg["model"] != "video" or cfg["fates"] != 3 or cfg["clip"] != list(range(6, 13)):
        raise ValueError("the observed-frame experiment requires the 3–6 h three-class video checkpoint")
    ae, std, _ = load_autoencoder(args.checkpoint / "ae", args.device)
    torch.manual_seed(args.seed)
    model = make_model(cfg, args.device, {"center": 0, "neighbors": 1}.get(args.variant), args.checkpoint)
    train_n = 0
    prefix = (
        PrefixContext(cfg["z"], args.variant == "history").to(args.device)
        if args.variant in ["latest", "history"]
        else None
    )
    if model.neighbor is not None or prefix is not None:
        adapter = model.neighbor if prefix is None else prefix
        if args.adapter_weights:
            adapter.load_state_dict(torch.load(args.adapter_weights, map_location=args.device, weights_only=True))
        else:
            train_n = fit_adapter(model, prefix, ae, std, pixels, data, args)
            torch.save(adapter.state_dict(), out / "adapter.pt")
    t = len(cfg["clip"])
    obs = torch.from_numpy(pixels[ids])
    target, emb = describe(uint8_to_float(obs[:, 6:].flatten(0, 1)))
    target, emb = target.reshape(len(ids), t, 2), emb.reshape(len(ids), t, -1)
    baseline_readout = crop_features(uint8_to_float(obs[:, 0]))
    quantile = np.random.default_rng(args.seed).random((len(ids), args.draws))
    frames = torch.tensor(cfg["clip"], device=args.device)
    rows, risks = [], []
    example_indices = {
        well: next(j for j, idx in enumerate(ids) if data["track"][idx].startswith(well))
        for well in np.unique([name[:4] for name in data["track"][ids]])
    }
    examples = {well: [] for well in example_indices}
    for cf in args.cutoffs:
        history = history_features(data["hand"], cf)
        features = np.c_[history, np.log1p(data["dose"])]
        clf = linear_model(features[~held], data["fate"][~held])
        prob = clf.predict_proba(features[ids])
        if list(clf.classes_) != [0, 1, 2]:
            raise ValueError("training cohort is missing a fate class")
        fates = (quantile[..., None] > prob.cumsum(1)[:, None, :]).sum(2).clip(0, 2)
        ctx = uint8_to_float(obs[:, cf])
        codes = encode(ae, ctx, std, batch=12)
        if prefix is not None:
            prefix_codes = encode(ae, uint8_to_float(obs[:, : cf + 1].flatten(0, 1)), std, batch=12)
            prefix_codes = prefix_codes.reshape(len(ids), cf + 1, *codes.shape[1:]).to(args.device)
            with torch.no_grad():
                codes = prefix(prefix_codes, torch.full((len(ids),), cf, device=args.device)).cpu()
        copy, ce = describe(ctx)
        rng = torch.Generator().manual_seed(args.seed)
        gen, ge, cond = [], [], []
        for j in range(len(ids)):
            z = torch.randn(args.draws, t, 4, 32, 32, generator=rng).to(args.device)
            images = draw_futures(model, ae, std, frames, codes[j : j + 1], cf, fates[j], z, args.steps)
            well = data["track"][ids[j]][:4]
            if j == example_indices[well]:
                tiles = ((images[:t] + 1) * 127.5).round().byte().numpy()
                examples[well].append((data["track"][ids[j]], cf, obs[j, cf].numpy(), tiles, obs[j, -1].numpy()))
            vals, rep = describe(images)
            gen.append(vals.reshape(args.draws, t, 2))
            ge.append(rep.reshape(args.draws, t, -1))
            end = crop_features(images[t - 1 :: t])
            ref = baseline_readout[j]
            valid = np.isfinite(end[:, [0, 3]]).all(1) & np.isfinite(ref[[0, 3]]).all()
            marker = (end[:, 0] < ref[0] / 2) & ((end[:, 3] + 1) > 2 * (ref[3] + 1))
            cond.append(marker[valid].mean() if valid.any() else np.nan)
        gen, ge = np.stack(gen), np.stack(ge)
        # Compare actual terminal nuclear morphology with a direct supervised estimate
        # and a pre-specified 50:50 blend with the generated 6 h marker frequency.
        hand = data["hand"]
        ok = np.isfinite(hand[:, [0, 12]][:, :, [0, 3]]).all((1, 2))
        real = (hand[:, 12, 0] < hand[:, 0, 0] / 2) & (hand[:, 12, 3] > 2 * hand[:, 0, 3])
        direct = linear_model(features[~held & ok], real[~held & ok]).predict_proba(features[ids])[:, 1]
        for j, idx in enumerate(ids):
            if ok[idx]:
                risks.append(
                    dict(
                        track=data["track"][idx],
                        cutoff_h=cf / 2,
                        event=int(real[idx]),
                        direct=direct[j],
                        generated=cond[j],
                        blend=(direct[j] + cond[j]) / 2,
                    )
                )
        for f in range(t):
            for dose in np.unique(data["dose"][ids]):
                ix = np.flatnonzero(data["dose"][ids] == dose)
                for method, val, representation in [
                    ("copy", copy[ix, None, :], ce[ix, None, :]),
                    ("generated", gen[ix, :, f, :], ge[ix, :, f, :]),
                ]:
                    rank, _ = rank_of_own(representation, emb[ix, f], np.arange(len(ix)))
                    error = np.nanmean(np.abs(val - target[ix, None, f, :]), axis=1)
                    for k, j in enumerate(ix):
                        rows.append(
                            dict(
                                track=data["track"][ids[j]],
                                dose=dose,
                                cutoff_h=cf / 2,
                                target_h=(6 + f) / 2,
                                method=method,
                                area_mae=error[k, 0],
                                color_mae=error[k, 1],
                                identity_rank=rank[k].mean(),
                                draws_valid=int(np.isfinite(val[k, :, 0]).sum()),
                            )
                        )
        print("finished", args.variant, cf / 2, "h", flush=True)
    pd.DataFrame(rows).to_csv(out / "trajectory.csv", index=False)
    pd.DataFrame(risks).to_csv(out / "risk.csv", index=False)
    example_figure(out, examples, cfg["clip"])
    (out / "settings.json").write_text(
        json.dumps(dict(**vars(args), train_n=train_n, n=len(ids)), indent=2, default=str)
    )


if __name__ == "__main__":
    main()
