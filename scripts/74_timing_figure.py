"""Plot the fixed-cohort timing forecasts and the prespecified two-hour reporter comparison."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from static2fate.forecast import ROOT


def main():
    tables = ROOT / "results/tables"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    fixed = pd.read_csv(tables / "timing_st_landmarks.csv").query("cohort == 'fixed'")
    for name, label, color, marker in [
        ("nuclear", "Nuclear measurements", "#187557", "o"),
        ("combined", "Nuclear + whole-cell shape", "#494f97", "s"),
        ("shape", "Whole-cell shape", "#9d5a1f", "^"),
    ]:
        values = fixed[fixed.method.eq(name)].groupby("minute").auroc.mean()
        left.plot(values.index / 60, values, label=label, color=color, marker=marker, lw=2)
    left.axhline(0.5, color="#666666", lw=1, ls="--", zorder=0)
    left.set(
        xticks=[0, 2, 4, 6], ylim=(0.35, 0.70), xlabel="Hours of observed images", ylabel="Mean within-field AUROC"
    )
    left.set_title("Does observing for longer help?", loc="left", fontweight="bold")
    left.legend(loc="upper left", frameon=False, fontsize=9)
    lines = ["DU145", "LNCaP", "PNT1A", "equal_line_mean"]
    for condition, label, offset, marker, color in [
        ("st", "Held-out cell line · staurosporine", 0.13, "o", "#494f97"),
        ("do", "Held-out drug · doxorubicin", -0.13, "s", "#a0513e"),
    ]:
        effects = pd.read_csv(tables / f"timing_{condition}_reporter_effects.csv")
        selection = effects.query(
            "death_type == 'all' and minute == 120 and metric == 'auroc' and comparison == 'add_reporter'"
        )
        frame = selection.set_index("line").loc[lines]
        err = np.vstack([frame.estimate - frame.ci_low, frame.ci_high - frame.estimate])
        right.errorbar(
            frame.estimate,
            np.arange(4)[::-1] + offset,
            xerr=err,
            fmt=marker,
            color=color,
            capsize=3,
            label=label,
            markersize=5,
        )
    right.axvline(0, color="#666666", lw=1, ls="--", zorder=0)
    right.set(
        yticks=np.arange(4)[::-1],
        yticklabels=["DU-145", "LNCaP", "PNT1A", "Three-line mean"],
        xlabel="AUROC change from adding caspase-3/7",
        ylim=(-1.15, 3.45),
    )
    right.set_title("Does the early reporter add information?", loc="left", fontweight="bold")
    right.legend(loc="lower left", frameon=False, fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3)
    fig.savefig(ROOT / "results/figures/dynamic_timing.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
