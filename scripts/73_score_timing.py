"""Replay a frozen timing score from observed cell measurements, without loading fate labels."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd

from static2fate.plate_validation import KEY
from static2fate.timing import load_timing_model, running_field_ranks, score_timing_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="CSV or Parquet with plate, well, field, track, minute and model measurements"
    )
    parser.add_argument("--model", type=Path, required=True, help="frozen timing or ranking JSON")
    parser.add_argument("--out", type=Path, required=True, help="new .csv or .parquet score table")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    if args.out.suffix.lower() not in {".csv", ".parquet"}:
        parser.error("choose a .csv or .parquet output")
    if args.input.suffix.lower() == ".csv":
        data = pd.read_csv(args.input, dtype=dict.fromkeys(KEY, "string"))
    elif args.input.suffix.lower() == ".parquet":
        data = pd.read_parquet(args.input)
    else:
        parser.error("expected a .csv or .parquet input")
    model = load_timing_model(args.model)
    scores = running_field_ranks(score_timing_tracks(data, model))
    scores["model_schema"] = model["schema"]
    scores["model_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        dest = Path(temp) / args.out.name
        if args.out.suffix.lower() == ".csv":
            scores.to_csv(dest, index=False)
        else:
            scores.to_parquet(dest, index=False)
        os.link(dest, args.out)
    print(f"{len(scores)} forecasts written to {args.out}")


if __name__ == "__main__":
    main()
