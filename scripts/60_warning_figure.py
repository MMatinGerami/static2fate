"""Summarize same-plate transfer and the terminal stain experiment from their small CSVs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from static2fate.forecast import ROOT


def main():
    tables = ROOT / "results/tables"
    calibration = pd.read_csv(tables / "locked_warning_calibration.csv")
    annexin = pd.read_csv(tables / "locked_warning_annexin_wells.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    colors = ["#18746d", "#8d4521"]
    for i, (dose, group) in enumerate(calibration[calibration.dose_nM > 39.06].groupby("dose_nM")):
        for j, (_, pair) in enumerate(group.groupby("held_well")):
            pair = pair.set_index("policy").loc[["two_well_calibration", "locked"]]
            x = pair.conservative_per_100
            y = 100 * pair.warned / pair.measured_crossings
            a.plot(x, y, color=colors[i], alpha=0.7, lw=1.2)
            a.scatter(x.iloc[0], y.iloc[0], edgecolor=colors[i], facecolor="white", zorder=3)
            a.scatter(x.iloc[1], y.iloc[1], color=colors[i], label=f"{dose:g} nM" if j == 0 else None)
    a.axvline(5, color="#666666", lw=1, ls="--")
    a.set(
        xlim=(0, 22),
        ylim=(0, 62),
        xlabel="False or unverifiable alerts per 100 baseline cells",
        ylabel="Measured crossings warned (%)",
    )
    a.set_title("A   Cost of a tighter threshold", loc="left")
    a.legend(frameon=False, loc="upper left")
    a.text(0.03, 0.04, "Open circles show calibration on the other two wells.", transform=a.transAxes, fontsize=8)
    means = annexin.groupby("dose_nM").mean(numeric_only=True)
    pos = np.arange(len(means))
    methods = [
        ("locked_score", "Condensation warning", "#666666", "o"),
        ("annexin_baseline", "Annexin V model, baseline image", "#876eac", "s"),
        ("annexin_history", "Annexin V model, 2 h of observations", colors[0], "D"),
    ]
    for j, (key, label, color, marker) in enumerate(methods):
        b.scatter(pos + (j - 1) * 0.14, means[key + "_auroc"], color=color, marker=marker, label=label, s=36)
    b.axhline(0.5, color="#666666", lw=1, ls="--")
    b.set_xticks(pos, labels=["Vehicle" if d == 0 else f"{d:g}" for d in means.index])
    b.set(ylim=(0.42, 0.84), xlabel="Staurosporine dose (nM)", ylabel="Mean within-well AUROC")
    b.set_title("B   Ranking terminal Annexin V positivity", loc="left")
    b.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in [a, b]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(ROOT / "results/figures/warning_transfer.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
