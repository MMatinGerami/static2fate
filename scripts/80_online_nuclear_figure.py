"""Show which baseline nuclei could be scored and whether updating improved timing discrimination."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from static2fate.forecast import ROOT


def main():
    directory = ROOT / "results/tables"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    cohorts = []
    for drug, label, color, marker, offset in [
        ("do", "Doxorubicin", "#34559b", "o", 0.12),
        ("bp", "Black phosphorus", "#984d22", "s", -0.12),
    ]:
        counts = pd.read_csv(directory / f"online_{drug}_coverage.csv").groupby("cadence").sum(numeric_only=True)
        fields = pd.read_csv(directory / f"online_{drug}_fields.csv")
        elig = (
            fields.query("eligibility=='lead_2h' and comparison=='update_vs_opening' and method=='updated'")
            .groupby("cadence")
            .cells.sum()
        )
        for cadence in [30, 3]:
            row = counts.loc[cadence]
            evaluated = elig.get(cadence, 0)
            cohorts.append(
                (
                    f"{label}\n{cadence} min",
                    np.array([evaluated, row.issued - evaluated, row.baseline - row.issued]) / row.baseline,
                )
            )
        effects = pd.read_csv(directory / f"online_{drug}_effects.csv")
        fx = effects.query(
            "eligibility=='lead_2h' and cadence==30 and comparison=='update_vs_opening' and metric=='auroc'"
        ).set_index("line")
        pos = pd.Series([3, 2, 1, 0], index=["DU145", "LNCaP", "PNT1A", "equal_line_mean"]).reindex(fx.index)
        if not fx.empty:
            verified = pd.read_csv(directory / f"online_{drug}_registration.csv").passed.sum()
            right.errorbar(
                fx.estimate,
                pos + offset,
                xerr=[fx.estimate - fx.ci_low, fx.ci_high - fx.estimate],
                fmt=marker,
                label=label if drug == "do" else f"Black phosphorus ({verified} verified fields)",
                color=color,
                capsize=3,
            )
    y = np.arange(4)[::-1]
    stacked = np.array([v for _, v in cohorts]) * 100
    start = np.zeros(4)
    for i, (label, color) in enumerate(
        [
            ("Updated, known timing", "#277358"),
            ("Updated, timing unavailable or ineligible", "#a8c9bc"),
            ("Opening score retained", "#dddfe3"),
        ]
    ):
        left.barh(y, stacked[:, i], left=start, height=0.56, color=color, label=label)
        start += stacked[:, i]
    left.set(
        yticks=y,
        yticklabels=[label for label, _ in cohorts],
        xlim=(0, 100),
        xlabel="Percent of all opening nuclei",
        ylim=(-1.75, 3.55),
    )
    left.legend(loc="lower left", frameon=False, fontsize=8)
    left.set_title("Who received an update?", loc="left", fontweight="bold")
    right.axvline(0, color="#777777", linestyle="--", lw=1, zorder=0)
    right.set(
        yticks=[3, 2, 1, 0],
        yticklabels=["DU-145", "LNCaP", "PNT1A", "Three-line mean"],
        xlabel="AUROC change from opening to two hours",
        ylim=(-1.4, 3.55),
    )
    right.legend(loc="lower left", frameon=False, fontsize=9)
    right.set_title("Did the update improve ranking?", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "results/figures/online_nuclear.png", facecolor="white", dpi=180)


if __name__ == "__main__":
    main()
