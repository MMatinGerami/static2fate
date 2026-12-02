"""Show one alignment recovery alongside paired effects across all evaluated fields."""

import importlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from static2fate.patch_alignment import HALF

audit = importlib.import_module("89_patch_alignment_audit")
study = audit.study


def example():
    # Select a geometry example by a disclosed rule. Ignore death labels.
    cond = "do"
    counts = pd.read_parquet(
        study.replay.WORK / cond / "audited.parquet", columns=["field", "track", "source", "cadence"]
    )
    for field, frame in counts.query("cadence==30").groupby("field"):
        with (
            np.load(study.WORK / cond / (field + ".npz")) as path,
            np.load(study.replay.download.reference_file(field, cond)) as ref,
        ):
            at = np.searchsorted(ref["frames"], [0, 40])
            masks = ref["mask"][at]
            origin, hard = path["fixed_origins"][0], path["hard_centers"][-1]
            ids = frame.set_index("track").source.reindex(path["track"]).to_numpy()
            y, x = origin.T
            h, k = hard.T
            keep = (ids == masks[0, y, x]) & (ids != masks[1, y, x]) & (ids == masks[1, h, k]) & (ids > 0)
            for i in np.flatnonzero(keep):
                with np.load(study.replay.download.RAW / (field + ".npz")) as raw:
                    images = raw["blue"][[0, 40]]
                return images, masks, origin[i], hard[i], ids[i], field, path["track"][i]
    raise ValueError("no illustration matched the selection rule")


def main():
    images, masks, origin, hard, source, field, track = example()
    fig = plt.figure(figsize=(10.2, 3.8))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1, 1, 1.9], left=0.025, right=0.98, top=0.81, bottom=0.23, wspace=0.12
    )
    mid = np.rint((origin + hard) / 2).astype(int)
    r = max(42, int(abs(origin - hard).max() / 2) + 24)
    lo = np.maximum(0, mid - r)
    hi = np.minimum(np.array(masks.shape[1:]), mid + r + 1)
    crops = images[:, lo[0] : hi[0], lo[1] : hi[1]]
    vmin, vmax = np.quantile(crops, [0.01, 0.997])
    for i, label in enumerate(["Opening image", "Two hours"]):
        ax = fig.add_subplot(gs[i])
        ax.imshow(crops[i], cmap="gray", vmin=vmin, vmax=vmax)
        mask = masks[i, lo[0] : hi[0], lo[1] : hi[1]]
        ax.contour(mask == source, levels=[0.5], colors=["#f2ce76"], linewidths=1)
        for pos, color, style in [(origin, "#ef826f", "--")] + ([(hard, "#50e5da", "-")] if i else []):
            y, x = pos - lo
            ax.add_patch(
                Rectangle(
                    (x - HALF - 0.5, y - HALF - 0.5),
                    2 * HALF + 1,
                    2 * HALF + 1,
                    fill=False,
                    edgecolor=color,
                    linestyle=style,
                    linewidth=1.5,
                )
            )
        ax.axis("off")
        ax.set_title(label, fontsize=11, loc="left")
    table = pd.read_csv(audit.TABLE / "patch_alignment_effects.csv").query(
        "minute==120 and a=='hard' and b=='fixed'"
    )
    centered = pd.read_csv(audit.TABLE / "patch_centered_summary.csv").query("method=='hard'")
    ax = fig.add_subplot(gs[2])
    ax.axvline(0, color="#858585", lw=0.8)
    for i, (category, name) in enumerate(
        [
            ("raw", "Raw field · 2 h"),
            ("center", "Crop center · 30 min"),
            ("peripheral_focal", "Focal-cell edge · 30 min"),
            ("peripheral_other", "Neighbor cell · 30 min"),
        ]
    ):
        for j, (cond, color, marker) in enumerate([("do", "#1c6774", "o"), ("bp", "#a45132", "s")]):
            if category == "raw":
                row = table[table.condition == cond].iloc[0]
                value = row.estimate
            else:
                row = centered[(centered.condition == cond) & (centered.zone == category)].iloc[0]
                value = row.delta_vs_centered
            y = 3 - i + (0.1 if j == 0 else -0.1)
            ax.hlines(y, 100 * row.ci_low, 100 * row.ci_high, color=color, linewidth=1.6)
            ax.plot(100 * value, y, marker, color=color, ms=5)
        ax.text(0.01, 3 - i + 0.26, name, fontsize=8.5, transform=ax.get_yaxis_transform())
    ax.set_ylim(-0.35, 3.62)
    ax.set_xlim(-2, 20)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Gain in same-cell pixels (percentage points)", fontsize=9)
    ax.set_title("Hard matching across fields", fontsize=11, loc="left")
    handles = [
        Line2D([], [], color=c, linestyle=s, label=l)
        for c, s, l in [
            ("#c5a651", "-", "Reference cell outline"),
            ("#e36d5f", "--", "Fixed patch"),
            ("#259d95", "-", "Matched patch"),
        ]
    ]
    fig.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0.015, 0.035), ncols=3, fontsize=8, frameon=False
    )
    ax.legend(
        handles=[
            Line2D([], [], color=c, marker=m, label=l)
            for c, m, l in [("#1c6774", "o", "Doxorubicin"), ("#a45132", "s", "Black phosphorus")]
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncols=2,
        fontsize=8,
        frameon=False,
    )
    fig.suptitle("Following a moving cell between observations", fontsize=15, y=0.96)
    fig.savefig(audit.TABLE.parent / "figures/patch_alignment.png", dpi=165)
    plt.close(fig)
    print(f"Illustrated {field}, opening nucleus {track}, published identity {int(source)}")


if __name__ == "__main__":
    main()
