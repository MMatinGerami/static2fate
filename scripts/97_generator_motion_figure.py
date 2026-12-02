"""Show a held-out generated forecast and the measured persistence of neighbor motion."""

import argparse
import importlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from static2fate.display import model_rgb
from static2fate.forecast import DATA, ROOT

study = importlib.import_module("95_tracked_generator")
audit = importlib.import_module("96_tracked_generator_audit")


def main(device):
    table = ROOT / "results/tables"
    with np.load(DATA / "cohort.npz") as data:
        names = data["track"]
        selected, fields, chosen, _ = study.design(data)
    field = sorted(set(fields[selected]))[0]
    with np.load(study.WORK / device / (field + ".npz")) as stored:
        track = stored["track"][0]
        gen = stored["clips"][0]
    idx = np.flatnonzero(names == track).item()
    pix = np.load(DATA / "pixels.npy", mmap_mode="r")

    def to_uint(x):
        return np.rint((x + 1) * 127.5).clip(0, 255).astype(np.uint8)

    tiles = [pix[idx, 5], to_uint(gen[0, 0]), to_uint(gen[1, 0]), pix[idx, 6]]
    fig = plt.figure(figsize=(10.2, 5.9), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.05, 1])
    region = audit.neighbor_mask(chosen[track][1])
    for i, (tile, label) in enumerate(
        zip(
            tiles,
            ["Observed · 2.5 h", "Original forecast · 3 h", "Tracked guidance · 3 h", "Observed · 3 h"],
            strict=True,
        )
    ):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(model_rgb(tile))
        ax.contour(region.astype(int), levels=[0.5], colors=["#f1bc64"], linewidths=0.8)
        ax.axis("off")
        ax.set_title(label, fontsize=10)
    ax = fig.add_subplot(grid[1, :2])
    t = pd.read_csv(table / "peripheral_motion_effects.csv").query("hours>0 and b=='fixed'")
    palette = ["#217581", "#ad522d"]
    for m, label, clr, off in [
        ("motion", "Image match", palette[1], 0.035),
        ("tracked", "Tracked displacement", palette[0], -0.035),
    ]:
        sub = t[t.a == m]
        x = np.arange(len(sub)) + off
        ax.errorbar(
            x,
            sub.delta,
            yerr=[sub.delta - sub.ci_low, sub.ci_high - sub.delta],
            fmt="o",
            color=clr,
            capsize=3,
            label=label,
        )
    ax.axhline(0, lw=0.8, ls="--", color="#888")
    ax.set_xticks(range(3), ["30 min", "1 h", "4 h"])
    ax.set_ylabel("Position error change (pixels)")
    ax.set_title("Neighbor movement versus a fixed position", loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax = fig.add_subplot(grid[1, 2:])
    t = pd.read_csv(table / "tracked_generator_effects.csv").query("region=='issue_region'")
    choices = [("tracked", "original"), ("moved_copy", "copy")]
    for y, (a, b) in enumerate(choices):
        row = t[(t.a == a) & (t.b == b)].iloc[0]
        ax.hlines(1 - y, row.ci_low, row.ci_high, color=palette[y], lw=2)
        ax.plot(row.delta, 1 - y, "o", color=palette[y])
    ax.axvline(0, lw=0.8, ls="--", color="#888")
    ax.set_yticks([1, 0], ["Generator", "Last image"])
    ax.set_xlabel("Change in pixel MAE (0–255 scale)")
    ax.set_title("Adding tracked motion at 30 min", loc="left", fontsize=11)
    ax.set_ylim(-0.6, 1.6)
    for axis in fig.axes[-2:]:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "results/figures/generator_motion.png", dpi=160)
    plt.close(fig)
    print("Illustrated", track, "draw 1")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    main(cmd.parse_args().device)
