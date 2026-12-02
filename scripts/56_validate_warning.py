"""Evaluate a locked model on a long-format table from a microscopy plate. CPU only."""

import argparse
import hashlib
import tempfile
from pathlib import Path

import pandas as pd

from static2fate.plate_validation import KEY, MODEL, load_model, replay, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="CSV or Parquet; plate, well, field, track, minute, dose_nM, area, hoechst_nuc_mean",
    )
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new run directory; existing results are preserved")
    if args.input.suffix.lower() == ".csv":
        data = pd.read_csv(args.input, dtype=dict.fromkeys(KEY, "string"))
    elif args.input.suffix.lower() == ".parquet":
        data = pd.read_parquet(args.input)
    else:
        parser.error("expected a .csv or .parquet observation table")
    model = load_model(args.model)
    cells, windows = replay(data, model)
    sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    rows = []
    for plate, g in cells.groupby("plate"):
        for dose, subset in [("all", g), *g.groupby("dose_nM")]:
            rows.append(
                dict(
                    plate=plate, dose_nM=dose, model_sha256=sha, threshold=model["threshold"], **summarize(subset)
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        dest = Path(temp) / "run"
        dest.mkdir()
        cells.to_parquet(dest / "first_alerts.parquet", index=False)
        windows.to_parquet(dest / "cutoff_scores.parquet", index=False)
        pd.DataFrame(rows).to_csv(dest / "summary.csv", index=False)
        dest.rename(args.out)
    print(f"{len(cells)} tracks across {cells.plate.nunique()} plate(s); results in {args.out}")


if __name__ == "__main__":
    main()
