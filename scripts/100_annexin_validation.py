"""Issue locked Annexin V forecasts on a new plate, evaluate measured endpoints, or bound the effect of missing calls."""

import argparse
from pathlib import Path

import pandas as pd

from static2fate.annexin import COLUMNS, HEADS, issue_reference
from static2fate.annexin_audit import endpoint_bounds, evaluate
from static2fate.plate_validation import KEY
from static2fate.timing import write_scores


def read_table(path, columns, *, prefix=False):
    if path.suffix.lower() == ".parquet":
        kwargs = {"filters": [("minute", "<=", 120)]} if prefix else {}
        return pd.read_parquet(path, columns=columns, **kwargs)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=columns, dtype={k: "string" for k in KEY})
    raise ValueError("expected a .parquet or .csv input")


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    steps = cmd.add_subparsers(dest="step", required=True)
    score = steps.add_parser("issue")
    score.add_argument("observations", type=Path)
    check = steps.add_parser("evaluate")
    bounds = steps.add_parser("bounds", help="bound the paired Brier difference over all issued forecasts")
    for parser in [check, bounds]:
        parser.add_argument("forecasts", type=Path)
        parser.add_argument("endpoints", type=Path)
    for parser in [score, check, bounds]:
        parser.add_argument("--out", type=Path, required=True)
    args = cmd.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.step == "issue":
        records = read_table(args.observations, KEY + ["dose_nM", "minute", *COLUMNS], prefix=True)
        result = issue_reference(records)
    else:
        forecasts = read_table(args.forecasts, KEY + ["dose_nM", "status", "model_sha256", *HEADS])
        labels = read_table(args.endpoints, KEY + ["annexin_positive"])
        # Align ID representation between inputs without stripping leading zeros.
        for df in [forecasts, labels]:
            df[KEY] = df[KEY].astype("string")
        result = (evaluate if args.step == "evaluate" else endpoint_bounds)(forecasts, labels)
    write_scores(result, args.out)


if __name__ == "__main__":
    main()
