"""Reproduce the observed-frame comparisons from their per-cell and replay outputs."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from static2fate.forecast import DATA, OUT, ROOT

TABLE = ROOT / "results/tables"


def neighbor_drift(tracks):
    """Median displacement of other nuclei relative to the focal nucleus, in native pixels."""
    results = {}
    groups = pd.Series(tracks).groupby(lambda i: tracks[i].rsplit("_", 1)[0])
    for field, names in groups:
        table = pd.read_parquet(DATA.parent / "tracks" / f"{field}.parquet")
        xy = table.pivot(index="particle", columns="frame", values=["y", "x"])
        full = np.stack([xy[c].reindex(columns=range(7, 14)).to_numpy() for c in ("y", "x")], -1)
        for name in names:
            focal = xy.index.get_loc(int(name.rsplit("_", 1)[1]))
            relative = full - full[focal]
            inside = np.max(np.abs(relative[:, :-1]), axis=2) < 64
            inside[focal] = False
            deltas = np.linalg.norm(np.diff(relative, axis=1), axis=2)
            observed = deltas[inside & np.isfinite(deltas)]
            results[name] = np.median(observed) if len(observed) else np.nan
    return pd.Series(results, name="neighbor_drift_px")


def paired_interval(diff):
    """Mean paired difference, 95% resampling fields within each held-out well."""
    diff = diff.dropna()
    if diff.empty:
        return np.nan, np.nan, np.nan, 0
    fields = diff.groupby(diff.index.str.rsplit("_", n=1).str[0]).agg(["sum", "count"])
    rng = np.random.default_rng(42)
    total = np.zeros((2000, 2))
    for _, g in fields.groupby(fields.index.str[:4]):
        ix = rng.integers(len(g), size=(len(total), len(g)))
        total += g.to_numpy()[ix].sum(1)
    lo, hi = np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975])
    return diff.mean(), lo, hi, len(diff)


def video_summary():
    runs = {
        variant: pd.read_csv(OUT / f"video_{variant}_seed4" / "trajectory.csv")
        for variant in ["original", "neighbors", "center", "latest", "history"]
    }
    original = runs["original"]
    tracks = original.track.unique()
    drift = neighbor_drift(tracks)
    rows = []

    def extract(variant, cutoff, method, col):
        d = runs[variant]
        return d[(d.cutoff_h == cutoff) & (d.method == method)].groupby("track")[col].mean()

    def compare(col, name, a, b, stratum="all"):
        if not a.index.equals(b.index):
            raise ValueError(f"{name}: mismatched paired tracks")
        ids = a.index if stratum == "all" else a.index[drift.reindex(a.index) >= 8]
        pair = pd.concat([a.loc[ids], b.loc[ids]], axis=1).dropna()
        mean, lo, hi, n = paired_interval(pair.iloc[:, 0] - pair.iloc[:, 1])
        rows.append(
            dict(
                comparison=name,
                stratum=stratum,
                metric=col,
                estimate_a=pair.iloc[:, 0].mean(),
                estimate_b=pair.iloc[:, 1].mean(),
                a_minus_b=mean,
                ci_low=lo,
                ci_high=hi,
                n_cells=n,
            )
        )

    for col in ["area_mae", "color_mae", "identity_rank"]:
        for cutoff in [0, 1, 2]:
            compare(
                col,
                f"generated vs copy at {cutoff} h",
                extract("original", cutoff, "generated", col),
                extract("original", cutoff, "copy", col),
            )
        compare(
            col,
            "2 h vs 0 h generated",
            extract("original", 2, "generated", col),
            extract("original", 0, "generated", col),
        )
        for stratum in ["all", "neighbor drift >=8 px"]:
            compare(
                col,
                "3x3 vs center attention",
                extract("neighbors", 2, "generated", col),
                extract("center", 2, "generated", col),
                stratum,
            )
        compare(
            col,
            "history vs latest context",
            extract("history", 2, "generated", col),
            extract("latest", 2, "generated", col),
        )
    p = pd.read_csv(OUT / "video_original_seed4/risk.csv").set_index("track")
    col = "six_hour_brier"
    for cutoff, g in p.groupby("cutoff_h"):
        for method in ["generated", "blend"]:
            compare(
                col, f"{method} vs direct at {cutoff} h", (g[method] - g.event) ** 2, (g.direct - g.event) ** 2
            )
    pd.DataFrame(rows).to_csv(TABLE / "observed_video.csv", index=False)


def prediction_summary():
    warning = pd.read_csv(OUT / "policy/warning_predictions.csv")
    vj = pd.read_csv(OUT / "vjepa_8frames/predictions.csv")
    comparisons = [
        ("one_hour_warning", warning, "history", "last_image", ["track", "frame"]),
        ("one_hour_warning", warning, "history", "dose_time", ["track", "frame"]),
    ]
    # Calculate effects per adapter seed; average effects, not probabilities, over training seeds.
    for seed in range(3):
        part = vj[vj.seed.isin([-1, seed])]
        comparisons.append((f"3.5h_adapter_seed{seed}", part, "lora_center", "frozen_center", ["track"]))
    comparisons += [
        ("3.5h_pooling", vj, "frozen_center", "frozen_global", ["track"]),
        ("3.5h_morphology", vj, "morphology_history", "frozen_global", ["track"]),
    ]
    rows = []
    for task, p, a, b, keys in comparisons:
        paired = p[p.method == a][keys + ["p", "event"]].merge(
            p[p.method == b][keys + ["p"]], on=keys, validate="one_to_one", suffixes=("_a", "_b")
        )
        metrics = []
        for well, g in paired.groupby(paired.track.str[:4]):
            for metric, func in [
                ("auroc", roc_auc_score),
                ("average_precision", average_precision_score),
                ("brier", lambda y, prob: np.mean((y - prob) ** 2)),
            ]:
                if metric != "brier" and g.event.nunique() < 2:
                    continue
                metrics.append(dict(metric=metric, well=well, a=func(g.event, g.p_a), b=func(g.event, g.p_b)))
        for metric, group in pd.DataFrame(metrics).groupby("metric"):
            effects = group.a - group.b
            rng = np.random.default_rng(42)
            draws = []
            for _, g in group.groupby(group.well.str[2:]):
                d = (g.a - g.b).to_numpy()
                draws.append(rng.choice(d, (2000, len(d))).sum(1))
            lo, hi = np.quantile(np.sum(draws, axis=0) / len(effects), [0.025, 0.975])
            rows.append(
                dict(
                    task=task,
                    method_a=a,
                    method_b=b,
                    metric=metric,
                    wells=len(group),
                    estimate_a=group.a.mean(),
                    estimate_b=group.b.mean(),
                    a_minus_b=effects.mean(),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    pd.DataFrame(rows).to_csv(TABLE / "observed_warning.csv", index=False)


def scorecard():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), layout="constrained")
    colors = ["#245986", "#c05b2c", "#467958"]
    warn = pd.read_csv(TABLE / "observed_warning.csv")
    row = warn[
        (warn.task == "one_hour_warning") & (warn.method_b == "last_image") & (warn.metric == "average_precision")
    ].iloc[0]
    ax = axes[0]
    ax.bar(
        ["Latest image", "With history"], [row.estimate_b, row.estimate_a], color=[colors[0], colors[2]], width=0.6
    )
    ax.set(title="One-hour warning", ylabel="Average precision within wells", ylim=(0, 0.45))
    video = pd.read_csv(TABLE / "observed_video.csv")
    video = video[video.comparison.str.startswith("generated vs copy") & (video.metric == "area_mae")]
    ax = axes[1]
    ax.plot([0, 1, 2], video.estimate_a, "o-", color=colors[1], label="Generated")
    ax.plot([0, 1, 2], video.estimate_b, "o-", color=colors[0], label="Copy latest")
    ax.set(
        title="Nuclear area at 3–6 h",
        xlabel="Observation time (h)",
        ylabel="Mean absolute error (pixels)",
        xticks=[0, 1, 2],
    )
    ax.legend(frameon=False)
    agent = pd.read_csv(TABLE / "observed_acquisition.csv")
    agent["fraction"] = agent.captured / agent.events
    ax = axes[2]
    for (name, label), color in zip(
        [
            ("round_robin", "Round-robin"),
            ("learned", "RL"),
            ("age_dose_priority", "Dose rate × cells × revisit time"),
        ],
        colors,
        strict=True,
    ):
        series = agent[agent.method == name].groupby("held").fraction.mean()
        ax.plot(series.index, series, "o-", color=color, label=label)
    ax.set(
        title="Imaging budget", xlabel="Held-out row", ylabel="Fraction detected within 30 min", ylim=(0.45, 0.85)
    )
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(ROOT / "results/figures/observed_forecasts.png", dpi=150)
    plt.close(fig)


def main():
    video_summary()
    prediction_summary()
    cap = pd.read_csv(OUT / "policy/captures.csv")
    budget = cap.groupby(["held", "train_seed", "method", "seed"]).agg(
        events=("events", "sum"), captured=("captured", "sum"), acquisitions=("acquisitions", "first")
    )
    budget.groupby(["held", "train_seed", "method"]).mean().to_csv(TABLE / "observed_acquisition.csv")
    scorecard()


if __name__ == "__main__":
    main()
