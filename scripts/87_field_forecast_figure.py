"""Plot paired forecast differences against the native opening on identical recipients."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from static2fate.forecast import ROOT


def main():
    directory = ROOT / "results/tables"
    update = pd.read_csv(directory / "field_normalization_effects.csv").query(
        "comparison == 'field_update_vs_opening' and line == 'equal_line_mean'"
    )
    corrected = pd.read_csv(directory / "field_update_effects.csv").query(
        "comparison == 'mean_preserved_update_vs_opening' and line == 'equal_line_mean'"
    )
    hela = pd.read_csv(directory / "field_update_annexin.csv").set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.31, top=0.75, wspace=0.4)
    colors = ["#14636e", "#a24a24"]
    legend = []
    for ax, metric, xlabel in zip(
        axes,
        ["auroc", "brier"],
        ["Change in AUROC (higher is better)", "Change in Brier error (lower is better)"],
        strict=True,
    ):
        ax.axvline(0, color="#888888", lw=0.9, ls="--")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#ededed")
        for i, drug in enumerate(["do", "bp", "hela"]):
            if drug == "hela" and metric == "brier":
                continue
            for j, (name, data, marker) in enumerate(
                [("field_update", update, "o"), ("mean_preserved_update", corrected, "s")]
            ):
                if drug == "hela":
                    row = hela.loc[name + "_minus_opening"]
                    estimate = row.auroc
                else:
                    row = data[(data.condition == drug) & (data.metric == metric)].iloc[0]
                    estimate = row.estimate
                y = 2 - i + (0.105 if j == 0 else -0.105)
                ax.hlines(y, row.ci_low, row.ci_high, color=colors[j], lw=1.6)
                ax.plot(estimate, y, marker=marker, color=colors[j], ms=5)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.45, 2.45)
        if metric == "auroc":
            ax.set_yticks([2, 1, 0], ["Doxorubicin", "Black phosphorus", "HeLa · Annexin V"])
        else:
            ax.set_yticks([2, 1, 0], ["", "", ""])
            ax.text(
                0.5,
                0,
                "Annexin V evaluated by ranking",
                ha="center",
                va="center",
                transform=ax.get_yaxis_transform(),
                color="#555555",
                fontsize=9,
            )
    for color, marker, name in zip(
        colors, ["o", "s"], ["Field-normalized update", "Update preserving the opening mean"], strict=True
    ):
        legend.append(Line2D([], [], marker=marker, color=color, label=name))
    fig.suptitle("Does the two-hour update improve on the opening image?", fontsize=15, y=0.93)
    fig.legend(handles=legend, loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(0.53, 0.015))
    fig.savefig(ROOT / "results/figures/field_forecast_updates.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
