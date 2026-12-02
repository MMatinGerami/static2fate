"""Show endpoint coverage and the sensitivity of the paired Brier comparison using aggregate tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from static2fate.forecast import ROOT


def main():
    tables = ROOT / "results/tables"
    coverage = pd.read_csv(tables / "endpoint_coverage.csv").groupby("reason").cells.sum()
    bounds = pd.read_csv(tables / "endpoint_bounds.csv").query("scope == 'all_issued'").set_index("endpoint")
    prevalence = pd.read_csv(tables / "endpoint_prevalence.csv").iloc[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")
    colors = ["#16665e", "#426681", "#426681", "#bc7440", "#426681"]
    reasons = ["official", "absent_last_live", "no_registered_field", "other_mask_only", "no_mask_readout"]
    names = [
        "Original endpoint call",
        "Track absent at last live frame",
        "Field lacks terminal image",
        "Mask reading only",
        "No finite mask reading",
    ]
    if coverage.get("unclaimed_geometric_match", 0):
        reasons.append("unclaimed_geometric_match")
        names.append("Unclaimed reciprocal match")
        colors.append("#735688")
    counts = coverage.reindex(reasons, fill_value=0)
    y = np.arange(len(counts))
    left.barh(y, counts, color=colors, height=0.58)
    for i, count in enumerate(counts):
        left.annotate(
            f"{count:,}", (count, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9
        )
    left.set(yticks=y, yticklabels=names, xlabel="Issued forecasts", xlim=(0, counts.max() * 1.23))
    left.invert_yaxis()
    left.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    left.set_title("Endpoint coverage", loc="left", weight="bold")
    right.set_title("Possible change in Brier error", loc="left", weight="bold")
    right.axvline(0, color="#777", lw=1, ls="--")
    series = [
        (bounds.loc["official"], "Original labels"),
        (bounds.loc["mask_expansion"], "Including mask readings"),
        (prevalence, "Fixed positive counts"),
    ]
    for i, (r, label) in enumerate(series):
        right.plot([r.lower, r.upper], [i, i], color="#16665e", lw=2, marker="|", ms=10)
        right.text(
            (r.lower + r.upper) / 2,
            i - 0.15,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
    right.set(xlim=(-0.026, 0.026), ylim=(2.6, -0.65), yticks=[], xlabel="Two-hour minus opening error")
    for ax in [left, right]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(ROOT / "results/figures/endpoint_coverage.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
