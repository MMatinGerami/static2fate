"""One-hour forecasts and retrospective replay of limited field acquisition.

A decision is a field/time acquisition. All fields are observed at baseline. Each later time
has a fixed budget. A detection requires a revealed positive frame at onset or 30 min later.
Only selected measurements update policy state. Full movies supply retrospective rewards.
"""

import argparse
import json

import numpy as np
import pandas as pd

from static2fate.forecast import (
    DATA,
    OUT,
    crossing,
    history_features,
    linear_model,
    risk_set,
    scores,
)


def risk_forecasts(d, out):
    hand, dose, tracks = d["hand"], d["dose"], d["track"]
    rows = np.array([s[0] for s in tracks])
    by_cutoff = [risk_set(hand, f) for f in range(11)]
    records = []
    for held in "CDE":
        for name in ["dose_time", "last_image", "history"]:
            design, targets, train, test, track, frames = [], [], [], [], [], []
            for f, (eligible, target) in enumerate(by_cutoff):
                ix = np.flatnonzero(eligible)
                feat = np.c_[np.log1p(dose[ix]), np.full(len(ix), f), np.full(len(ix), f * f)]
                if name != "dose_time":
                    feat = np.c_[feat, history_features(hand[ix], f, history=name == "history")]
                design.append(feat)
                targets.extend(target[ix])
                train.extend(rows[ix] != held)
                test.extend(rows[ix] == held)
                track.extend(tracks[ix])
                frames.extend([f] * len(ix))
            X, y = np.concatenate(design), np.array(targets).astype(int)
            p = linear_model(X[train], y[train]).predict_proba(X[test])[:, 1]
            records.append(
                pd.DataFrame(
                    dict(
                        track=np.array(track)[test],
                        frame=np.array(frames)[test],
                        method=name,
                        event=y[test],
                        p=p,
                        held=held,
                    )
                )
            )
    pred = pd.concat(records, ignore_index=True)
    pred.to_csv(out / "warning_predictions.csv", index=False)
    summary = []
    for (held, name), s in pred.groupby(["held", "method"]):
        for frame, g in [("all", s), *s.groupby("frame")]:
            summary.append(dict(held=held, method=name, frame=frame, **scores(g.event.to_numpy(), g.p.to_numpy())))
    pd.DataFrame(summary).to_csv(out / "warning_scores.csv", index=False)


def acquisition_risk(d, test_row):
    """Risk given the current acquired image, dose, baseline and time. No intermediate images."""
    h, dose = d["hand"], d["dose"]
    rows = np.array([s[0] for s in d["track"]])
    logh = np.log1p(np.maximum(h, 0))

    def features(f):
        return np.c_[
            logh[:, f], logh[:, f] - logh[:, 0], np.log1p(dose), np.full(len(h), f), np.full(len(h), f * f)
        ]

    X, y, groups = [], [], []
    for f in range(11):
        eligible, target = risk_set(h, f)
        X.append(features(f)[eligible])
        y.extend(target[eligible])
        groups.extend(rows[eligible])
    X, y, groups = np.concatenate(X), np.array(y), np.array(groups)
    prob = np.zeros(h.shape[:2])
    for held in "CDE":
        # Even training-state risk estimates exclude the policy's held-out wells.
        train = (groups != held) & (groups != test_row)
        model = linear_model(X[train], y[train])
        for f in range(13):
            prob[rows == held, f] = model.predict_proba(features(f)[rows == held])[:, 1]
    return prob


def episode(fields, prob, visible, present, onset, budget, theta, rng, method, dose_priority=None):
    n = len(fields)
    if not 0 < budget <= n:
        raise ValueError(f"budget must be between 1 and {n}")
    last = np.zeros(n, int)
    seen = np.zeros(len(onset), bool)
    detected = np.zeros(len(onset), bool)
    risk = prob[:, 0].copy()
    priority = rng.permutation(n)
    actions, rewards, gradients = [], [], []
    for frame in range(1, 13):
        means, uncertainty, active = [], [], []
        for ix in fields:
            p = risk[ix[~seen[ix]]]
            means.append(p.mean() if len(p) else 0)
            uncertainty.append(np.mean(p * (1 - p)) if len(p) else 0)
            active.append(len(p))
        x = np.column_stack(
            [(frame - last) / 4, np.array(means) * 5, np.array(uncertainty) * 5, np.log1p(active) / 4]
        )
        gradient = np.zeros(x.shape[1])
        if method == "round_robin":
            selected = priority[(np.arange(budget) + (frame - 1) * budget) % n]
        elif method in ("dose_priority", "age_dose_priority"):
            weight = frame - last if method == "age_dose_priority" else 1
            selected = np.lexsort((priority, -dose_priority * weight))[:budget]
        elif method in ("risk_priority", "age_risk_priority"):
            weight = frame - last if method == "age_risk_priority" else 1
            selected = np.lexsort((priority, -np.array(means) * np.array(active) * weight))[:budget]
        elif method == "uncertainty":
            selected = np.lexsort((priority, -np.array(uncertainty)))[:budget]
        else:
            available = np.arange(n)
            selected = []
            for _ in range(budget):
                logits = x[available] @ theta
                p = np.exp(logits - logits.max())
                p /= p.sum()
                j = (
                    rng.choice(len(available), p=p)
                    if method == "train"
                    else np.lexsort((priority[available], -logits))[0]
                )
                gradient += x[available[j]] - p @ x[available]
                selected.append(available[j])
                available = np.delete(available, j)
        previous = detected.sum()
        for g in selected:
            ix = fields[g]
            observed = ix[present[ix, frame]]
            positive = observed[visible[observed, frame]]
            detected[positive[frame - onset[positive] <= 1]] = True
            seen[positive] = True
            risk[observed] = prob[observed, frame]
            last[g] = frame
        actions.extend((frame, g) for g in selected)
        rewards.append(detected.sum() - previous)
        gradients.append(gradient)
    return detected, actions, np.asarray(rewards), np.asarray(gradients)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()
    out = OUT / "policy"
    out.mkdir(exist_ok=True, parents=True)
    d = np.load(DATA / "cohort.npz")
    risk_forecasts(d, out)
    visible, present, onset = crossing(d["hand"])
    # A missing baseline makes the ratio undefined.
    if not present[:, 0].all():
        raise ValueError("all analysed cells require a measured baseline")
    names = np.array([s.rsplit("_", 1)[0] for s in d["track"]])
    groups = {
        r: [np.flatnonzero(names == g) for g in np.unique(names[np.char.startswith(names, r)])] for r in "CDE"
    }
    captures, decisions, weights = [], [], []
    for held in "CDE":
        prob = acquisition_risk(d, held)
        training_rows = [r for r in "CDE" if r != held]
        for train_seed in [args.seed, args.seed + 1, args.seed + 2]:
            rng = np.random.default_rng(train_seed)
            theta = np.zeros(4)
            running = np.zeros((2, 12))
            for k in range(args.episodes):
                r = k % 2
                _, _, reward, grad = episode(
                    groups[training_rows[r]], prob, visible, present, onset, args.budget, theta, rng, "train"
                )
                returns = np.cumsum(reward[::-1])[::-1]
                adv = returns - running[r]
                running[r] += 0.1 * adv
                theta += 0.025 * np.clip((adv[:, None] * grad).mean(0), -2, 2)
            # Fixed allocation by expected event count from train wells at the same dose and
            # the number of tracks present at baseline. This isolates dose/layout advantages.
            train = ~np.char.startswith(names, held)
            dose = d["dose"]
            rate = {v: np.mean(onset[train & (dose == v)] < 13) for v in np.unique(dose)}
            priority_scores = np.array([len(ix) * rate[dose[ix[0]]] for ix in groups[held]])
            for seed in range(20):
                for method in [
                    "round_robin",
                    "dose_priority",
                    "age_dose_priority",
                    "risk_priority",
                    "age_risk_priority",
                    "uncertainty",
                    "learned",
                ]:
                    found, actions, _, _ = episode(
                        groups[held],
                        prob,
                        visible,
                        present,
                        onset,
                        args.budget,
                        theta,
                        np.random.default_rng(seed),
                        method,
                        priority_scores,
                    )
                    for dose in np.unique(d["dose"]):
                        real = np.char.startswith(names, held) & (d["dose"] == dose) & (onset < 13)
                        captures.append(
                            dict(
                                held=held,
                                train_seed=train_seed,
                                method=method,
                                seed=seed,
                                dose=dose,
                                events=real.sum(),
                                captured=found[real].sum(),
                                acquisitions=len(actions),
                                baseline_fields=len(groups[held]),
                            )
                        )
                    decisions.extend(
                        dict(
                            held=held,
                            train_seed=train_seed,
                            method=method,
                            seed=seed,
                            frame=f,
                            field=names[groups[held][g][0]],
                        )
                        for f, g in actions
                    )
            weights.append(dict(held=held, train_seed=train_seed, weights=theta.tolist()))
    pd.DataFrame(captures).to_csv(out / "captures.csv", index=False)
    pd.DataFrame(decisions).to_csv(out / "decisions.csv", index=False)
    (out / "policy.json").write_text(json.dumps(dict(**vars(args), fits=weights), indent=2))


if __name__ == "__main__":
    main()
