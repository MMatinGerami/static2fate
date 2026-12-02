"""Check DU-145 field identity against independently recorded phase images before expanding the audit."""

import importlib

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

from static2fate.forecast import ROOT

download = importlib.import_module("76_vicar_two_hours")
TABLE = ROOT / "results/tables"


def phase_ranks(image):
    image = image.astype(np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("expected a finite single-plane image")
    detail = image - gaussian_filter(image, sigma=24)
    r = rankdata(detail[::4, ::4]).astype(float)
    r -= r.mean()
    length = np.linalg.norm(r)
    return r / length if length > 0 else np.full_like(r, np.nan)


def verify(blue, phase):
    # Axes are time, blue field and phase field. Normalized rank-vector products are Spearman correlations.
    correlations = blue @ phase.swapaxes(1, 2)
    rows = []
    for i in range(correlations.shape[1]):
        own = correlations[:, i, i]
        wrong = np.arange(correlations.shape[1]) != i
        forward = correlations[:, i, wrong]
        reverse = correlations[:, wrong, i]
        lead = own.mean() - max(forward.mean(axis=0).max(), reverse.mean(axis=0).max())
        first = bool((own > forward.max(axis=1)).all() and (own > reverse.max(axis=1)).all())
        rows.append(
            dict(
                start=own[0],
                two_hours=own[1],
                mean_pair=own.mean(),
                margin=lead,
                first_both_times=first,
                passed=bool(first and own.mean() >= 0.10 and lead >= 0.05),
            )
        )
    return pd.DataFrame(rows)


def run():
    cache = download.RAW / "phase"
    cache.mkdir(exist_ok=True, parents=True)
    records = []
    for condition in ["do", "bp"]:
        fields = [f"DU145_{condition}_{i}" for i in range(1, 8)]
        missing = [f for f in fields if not (cache / (f + ".npz")).exists()]
        if missing:
            with download.source.archive(2601562, "QPI_annotated_timelapse_DU145.zip") as archive:
                for field in missing:
                    frames = np.array([0, 40])
                    qpi = download.source.sampled_pages(archive, f"QPI_{field}.tif", frames)
                    if qpi.shape != (2, 600, 600) or not np.isfinite(qpi).all():
                        raise ValueError(f"invalid phase image pair from {field}")
                    download.save_prefix(cache / (field + ".npz"), frames=frames, qpi=qpi)
                    print(field, flush=True)
        blue, phase = [], []
        for field in fields:
            with np.load(download.RAW / (field + ".npz")) as raw, np.load(cache / (field + ".npz")) as other:
                np.testing.assert_array_equal(other["frames"], [0, 40])
                blue.append([phase_ranks(image) for image in raw["blue"][[0, 40]]])
                phase.append([phase_ranks(image) for image in other["qpi"]])
        rows = verify(np.stack(blue, axis=1), np.stack(phase, axis=1))
        records.append(rows.assign(field=fields, condition=condition))
    pd.concat(records, ignore_index=True).to_csv(TABLE / "online_phase_registration.csv", index=False)


if __name__ == "__main__":
    run()
