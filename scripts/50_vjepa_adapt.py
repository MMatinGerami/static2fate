"""Test global/central pooling and final-block Q/V LoRA on future condensation.

Caches frozen penultimate tokens per run in float16. All model fitting uses other wells.
The primary target is first visible condensation within an hour of the eighth observation.
"""

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import VJEPA2Model

from static2fate.forecast import DATA, OUT, history_features, linear_model, risk_set, scores

MODEL = "facebook/vjepa2-vitl-fpc64-256"


def pool(tokens, side, central):
    grid = tokens.reshape(len(tokens), -1, side, side, tokens.shape[-1])
    if central:
        margin = side // 4
        grid = grid[:, :, margin : side - margin, margin : side - margin]
    return grid.mean((1, 2, 3))


class LowRank(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=8, choices=[2, 4, 6, 8, 10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--encoder", default=MODEL, help="cached model name or mounted checkpoint directory")
    ap.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="accelerator for the model experiment (default: CUDA)",
    )
    ap.add_argument("--rows", nargs="+", choices=list("CDE"), default=list("CDE"))
    args = ap.parse_args()
    out = OUT / f"vjepa_{args.frames}frames"
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(DATA / "cohort.npz")
    eligible, y = risk_set(data["hand"], args.frames - 1)
    ids = np.where(eligible)[0]
    y = y[ids].astype(int)
    pixels = np.load(DATA / "pixels.npy", mmap_mode="r")
    tracks = data["track"][ids]
    row = np.array([s[0] for s in tracks])
    doses = data["dose"][ids]
    enc = VJEPA2Model.from_pretrained(args.encoder, local_files_only=True, crop_size=128).encoder.eval()
    enc.requires_grad_(False).to(args.device)
    side = pixels.shape[-1] // enc.config.patch_size
    shape = (len(ids), args.frames // enc.config.tubelet_size * side**2, enc.config.hidden_size)
    # Temporary run-specific cache. Never trust tokens from another ordering or preprocessing.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache = np.lib.format.open_memmap(Path(tmp) / "tokens.npy", mode="w+", dtype="float16", shape=shape)
        mean = torch.tensor([0.485, 0.456, 0.406], device=args.device).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=args.device).view(1, 1, 3, 1, 1)
        tail = enc.layer[-1]
        with torch.no_grad():
            for i in range(0, len(ids), 12):
                x = torch.from_numpy(pixels[ids[i : i + 12], : args.frames]).to(args.device).float() / 255
                z = enc.embeddings((x - mean) / std)
                for block in enc.layer[:-1]:
                    z = block(z)[0]
                cache[i : i + len(z)] = z.half().cpu().numpy()
        norm = enc.layernorm
        del enc

        def tokens(ix):
            return torch.from_numpy(np.array(cache[ix], copy=True)).to(args.device).float()

        @torch.no_grad()
        def extract(block):
            glob, center = [], []
            for i in range(0, len(ids), 24):
                z = norm(block(tokens(slice(i, i + 24)))[0])
                glob.append(pool(z, side, False).cpu().numpy())
                center.append(pool(z, side, True).cpu().numpy())
            return np.concatenate(glob), np.concatenate(center)

        global_x, center_x = extract(tail)
        hand = history_features(data["hand"], args.frames - 1)[ids]
        predictions = []

        def evaluate(feat, name, seed, held, tr, te):
            clf = linear_model(feat[tr], y[tr])
            predictions.append(
                pd.DataFrame(
                    dict(
                        track=tracks[te],
                        dose=doses[te],
                        held=held,
                        method=name,
                        seed=seed,
                        event=y[te],
                        p=clf.predict_proba(feat[te])[:, 1],
                    )
                )
            )
            return clf

        for held in args.rows:
            tr, te = np.flatnonzero(row != held), np.flatnonzero(row == held)

            evaluate(hand, "morphology_history", -1, held, tr, te)
            evaluate(global_x, "frozen_global", -1, held, tr, te)
            evaluate(center_x, "frozen_center", -1, held, tr, te)
            for seed in args.seeds:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                adapted = copy.deepcopy(tail)
                for name in ("query", "value"):
                    setattr(adapted.attention, name, LowRank(getattr(adapted.attention, name)).to(args.device))
                head = nn.Linear(center_x.shape[1], 1).to(args.device)
                opt = torch.optim.AdamW(
                    [
                        dict(params=head.parameters(), lr=1e-3),
                        dict(params=[v for v in adapted.parameters() if v.requires_grad], lr=1e-4),
                    ]
                )
                for _ in range(args.epochs):
                    order = rng.permutation(tr)
                    for i in range(0, len(tr), 16):
                        ix = order[i : i + 16]
                        z = pool(norm(adapted(tokens(ix))[0]), side, True)
                        logits = head(z)[:, 0]
                        target = torch.tensor(y[ix], device=args.device, dtype=torch.float32)
                        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                _, feat = extract(adapted)
                readout = evaluate(feat, "lora_center", seed, held, tr, te)
                scale = readout.named_steps["standardscaler"]
                logistic = readout.named_steps["logisticregression"]
                torch.save(
                    {
                        "model": MODEL,
                        "crop_size": 128,
                        "frames": args.frames,
                        "rank": 4,
                        "epochs": args.epochs,
                        "seed": seed,
                        "held_row": held,
                        "adapter": {
                            name: v.detach().cpu() for name, v in adapted.named_parameters() if v.requires_grad
                        },
                        "feature_mean": torch.from_numpy(scale.mean_),
                        "feature_scale": torch.from_numpy(scale.scale_),
                        "coefficient": torch.from_numpy(logistic.coef_),
                        "intercept": torch.from_numpy(logistic.intercept_),
                    },
                    out / f"lora_{held}_seed{seed}.pt",
                )
                print(held, seed, "evaluated", flush=True)
        pred = pd.concat(predictions, ignore_index=True)
        pred.to_csv(out / "predictions.csv", index=False)
        rows = []
        for (held, name, seed), group in pred.groupby(["held", "method", "seed"]):
            for dose, part in [("all", group), *group.groupby("dose")]:
                rows.append(
                    dict(
                        held=held,
                        method=name,
                        seed=seed,
                        dose=dose,
                        **scores(part.event.to_numpy(), part.p.to_numpy()),
                    )
                )
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)


if __name__ == "__main__":
    main()
