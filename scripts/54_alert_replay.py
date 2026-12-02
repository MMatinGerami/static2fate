"""Run a CPU-only held-out-well benchmark and count one prospective alert per tracked cell."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from static2fate.forecast import DATA, OUT, ROOT, crossing, linear_model
from static2fate.warnings import (
    MODELS,
    choose_threshold,
    coverage_reason,
    feature_panel,
    first_alert,
    observation_masks,
    outcomes,
)

BUDGET = 5
TABLE = ROOT / "results/tables"


def predict(features, target, fit_mask, score_mask, method):
    x = features[method]
    out = np.full(score_mask.shape, np.nan)
    if method == "extrapolation":
        out[score_mask] = x[score_mask, 0]
    else:
        model = linear_model(x[fit_mask], target[fit_mask])
        out[score_mask] = model.predict_proba(x[score_mask])[:, 1]
    if not np.isfinite(out[score_mask]).all():
        raise ValueError(f"{method} returned a nonfinite score for an observed cutoff")
    return out


def evaluate_folds(data, observed, complete, followup, positive, onset):
    tracks = data["track"]
    row = np.array([s[0] for s in tracks])
    features = feature_panel(data["hand"], data["dose"])
    alerts, windows, calibration = [], [], []
    for method in MODELS:
        # The single-row models supply out-of-row scores for threshold selection.
        # Each outer threshold sees only scores generated inside its two training rows.
        single_fit = {
            r: predict(features, positive, complete & (row == r)[:, None], observed & (row != r)[:, None], method)
            for r in "CDE"
        }
        for held in "CDE":
            a, b = [r for r in "CDE" if r != held]
            train, test = row != held, row == held
            inner = np.where((row == a)[:, None], single_fit[b], single_fit[a])[train]
            threshold = choose_threshold(inner, onset[train], followup[train], BUDGET)
            val = outcomes(first_alert(inner, threshold), onset[train], followup[train])
            calibration.append(
                dict(
                    held=held,
                    method=method,
                    threshold=threshold,
                    n_train=int(train.sum()),
                    inner_timely=np.isin(val, ["30_min", "60_min"]).sum(),
                    inner_false=(val == "false").sum(),
                    inner_unverifiable=(val == "unverifiable").sum(),
                )
            )
            score = predict(features, positive, complete & train[:, None], observed & test[:, None], method)[test]
            first = first_alert(score, threshold)
            result = outcomes(first, onset[test], followup[test])
            alerts.append(
                pd.DataFrame(
                    dict(
                        track=tracks[test],
                        held=held,
                        method=method,
                        threshold=threshold,
                        first_frame=first,
                        outcome=result,
                    )
                )
            )
            cells, f = np.where(complete[test])
            windows.append(
                pd.DataFrame(
                    dict(
                        track=tracks[test][cells],
                        frame=f,
                        method=method,
                        event=positive[test][cells, f],
                        score=score[cells, f],
                    )
                )
            )
    return pd.concat(alerts, ignore_index=True), pd.concat(windows, ignore_index=True), pd.DataFrame(calibration)


def counts(s):
    n = len(s)
    n30 = (s.outcome == "30_min").sum()
    n60 = (s.outcome == "60_min").sum()
    events = (s.coverage != "no_crossing").sum()
    false = (s.outcome == "false").sum()
    unresolved = (s.outcome == "unverifiable").sum()
    return dict(
        tracks=n,
        events=events,
        alerts=(s.first_frame >= 0).sum(),
        timely=n30 + n60,
        lead_30=n30,
        lead_60=n60,
        false=false,
        unverifiable=unresolved,
        sensitivity=(n30 + n60) / events if events else np.nan,
        timely_outside_original=(
            s.outcome.isin(["30_min", "60_min"]) & (s.coverage != "originally_covered")
        ).sum(),
        lead_60_with_intervening_gap=s.gap_before_60min_crossing.sum(),
        false_per_100=100 * false / n,
        conservative_per_100=100 * (false + unresolved) / n,
    )


def rank_and_effects(windows, alerts):
    by_well = []
    for (well, method), s in windows.groupby([windows.track.str[:4], "method"]):
        by_well.append(
            dict(
                well=well,
                method=method,
                windows=len(s),
                positive=s.event.sum(),
                average_precision=average_precision_score(s.event, s.score),
                auroc=roc_auc_score(s.event, s.score),
            )
        )
    rank = pd.DataFrame(by_well)
    pairs = []
    for comparator in ["two_markers", "extrapolation", "original_history"]:
        for metric in ["average_precision", "auroc", "timely_fraction", "false_per_100"]:
            if metric in rank.columns:
                diff = rank.pivot(index="well", columns="method", values=metric)
                delta = diff.all_measurements - diff[comparator]
                num = delta
                den = pd.Series(1, index=num.index)
            else:
                status = alerts.assign(
                    amount=alerts.outcome.isin(["30_min", "60_min"])
                    if metric == "timely_fraction"
                    else 100 * (alerts.outcome == "false")
                )
                by = status.groupby([status.track.str[:4], "method"]).amount.sum().unstack()
                num = by.all_measurements - by[comparator]
                ref = alerts[alerts.method == "all_measurements"]
                den = (
                    (ref.coverage != "no_crossing").groupby(ref.track.str[:4]).sum()
                    if metric == "timely_fraction"
                    else ref.groupby(ref.track.str[:4]).size()
                )
            # Paired well resampling stratified by dose (3 wells per dose). Fixed predictions.
            cluster = pd.concat([num.rename("num"), den.rename("den")], axis=1)
            rng = np.random.default_rng(42)
            sums = np.zeros((2000, 2))
            for _, g in cluster.groupby(cluster.index.str[2:]):
                ids = rng.integers(len(g), size=(len(sums), len(g)))
                sums += g.to_numpy()[ids].sum(1)
            lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
            pairs.append(
                dict(
                    method="all_measurements",
                    comparator=comparator,
                    metric=metric,
                    difference=num.sum() / den.sum(),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    return rank, pd.DataFrame(pairs)


def main():
    out = OUT / "alerts"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / "cohort.npz") as data:
        if list(data["columns"][[0, 3]]) != ["area", "hoechst_nuc_mean"]:
            raise ValueError("unexpected marker column order")
        observed, complete, followup, positive, onset = observation_masks(data["hand"])
        _, present, _ = crossing(data["hand"])
        reason = coverage_reason(present, observed, complete, followup, positive, onset)
        audit = pd.DataFrame(
            dict(
                track=data["track"],
                dose=data["dose"],
                onset=onset,
                coverage=reason,
                opportunities=(observed & positive).sum(1),
                original_opportunities=(complete & positive).sum(1),
            )
        )
        alerts, windows, calibration = evaluate_folds(data, observed, complete, followup, positive, onset)
    alerts = alerts.merge(audit, on="track", validate="many_to_one")
    ids = pd.Index(audit.track).get_indexer(alerts.track)
    alerts["gap_before_60min_crossing"] = (alerts.outcome == "60_min") & ~present[ids, alerts.first_frame + 1]
    summary = []
    for (held, method), s in alerts.groupby(["held", "method"]):
        summary.append(dict(held=held, method=method, **counts(s)))
    for method, s in alerts.groupby("method"):
        summary.append(dict(held="all", method=method, **counts(s)))
    rank, pairs = rank_and_effects(windows, alerts)
    audit.to_csv(out / "coverage_by_track.csv", index=False)
    alerts.to_csv(out / "first_alerts.csv", index=False)
    windows.to_csv(out / "strict_window_scores.csv", index=False)
    calibration.to_csv(TABLE / "alert_thresholds.csv", index=False)
    audit.groupby([audit.track.str[0].rename("held"), "dose", "coverage"]).size().rename("cells").to_csv(
        TABLE / "alert_coverage.csv"
    )
    pd.DataFrame(summary).to_csv(TABLE / "alert_replay.csv", index=False)
    rank.to_csv(TABLE / "alert_window_ranking.csv", index=False)
    pairs.to_csv(TABLE / "alert_paired_effects.csv", index=False)


if __name__ == "__main__":
    main()
