"""Show the Hoechst measurements and their overlap with published cell masks in field one."""

import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

from static2fate.fields import segment_nuclei_classical
from static2fate.forecast import ROOT


def main():
    v = importlib.import_module("62_vicar_replay")
    panels = [("DU145", 0), ("PNT1A", 0), ("LNCaP", 0), ("DU145", 12)]
    fig, axes = plt.subplots(2, len(panels), figsize=(10, 5.6), layout="constrained")
    for col, (line, start) in enumerate(panels):
        stem = f"{line}_st_1" + ("_6to18.npz" if start else ".npz")
        with np.load(v.SOURCE.RAW / stem) as field:
            selected = np.searchsorted(field["frames"], [20 * start, 20 * (start + 6)])
            blue, cell = field["blue"][selected], field["mask"][selected]
        nucleus = segment_nuclei_classical(
            blue,
            sigma=2 * v.LENGTH_SCALE,
            min_area=round(80 * v.LENGTH_SCALE**2),
            min_distance=round(9 * v.LENGTH_SCALE),
        )
        lo, hi = np.percentile(blue[0], [5, 99.5])
        for row, t in enumerate([start, start + 6]):
            display = np.repeat(np.clip((blue[row] - lo) / max(1, hi - lo), 0, 1)[:, :, None], 3, axis=-1)
            candidates = v.match_nuclei(nucleus[row], cell[row], blue[row])
            matched, _ = v.unique_matches(candidates, 0.6)
            # Each retained row corresponds to a nonempty segmentation label in increasing label order.
            labels = np.unique(nucleus[row])
            labels = labels[labels != 0]
            kept = np.isin(nucleus[row], labels[matched.index])
            display[find_boundaries(cell[row])] = [0.95, 0.50, 0.24]
            display[find_boundaries(np.where(kept, nucleus[row], 0))] = [0.10, 0.86, 0.75]
            ax = axes[row, col]
            ax.imshow(display)
            ax.set_title(f"{line}  ·  {t} h", fontsize=10)
            ax.axis("off")
    fig.supxlabel(
        "Orange: published whole-cell boundaries. Teal: nuclei associated with a unique cell ID.", fontsize=10
    )
    fig.savefig(ROOT / "results/figures/vicar_nuclei.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
