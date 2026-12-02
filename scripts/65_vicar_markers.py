"""Audit the two parts of the external endpoint and the effect of the measured frame background."""

import pandas as pd

from static2fate.forecast import OUT, ROOT
from static2fate.plate_validation import KEY, RELATIVE_MODEL, load_model, replay, summarize


def component_counts(records, cells, start_hour):
    baseline = records[records.minute == 0][KEY + ["area", "hoechst_nuc_mean"]].rename(
        columns={"area": "baseline_area", "hoechst_nuc_mean": "baseline_hoechst"}
    )
    frame = records.merge(baseline, on=KEY, validate="many_to_one").merge(
        cells[KEY + ["death_minute", "death_type"]], on=KEY, validate="many_to_one"
    )
    frame = frame.dropna(subset=["area", "hoechst_nuc_mean", "baseline_area", "baseline_hoechst"])
    frame["small"] = frame.area < 0.5 * frame.baseline_area
    frame["bright"] = frame.hoechst_nuc_mean > 2 * frame.baseline_hoechst
    frame["crossed"] = frame.small & frame.bright
    since_start = frame.death_minute - start_hour * 60
    death = frame.death_type.isin([1, 2]) & since_start.between(0, 360)
    frame["observed_near_death"] = death & ((frame.minute - since_start).abs() <= 15)
    per = frame.groupby(KEY)[["small", "bright", "crossed", "observed_near_death"]].any()
    return per.reset_index()


def cumulative_du145():
    observations = []
    for h in [0, 6, 12]:
        data = pd.read_parquet(OUT / "vicar" / f"from_{h}h" / "all_matched_observations.parquet")
        data = data[data.line.eq("DU145")].copy()
        if h:
            data = data[data.minute > 0]  # consecutive windows share a recorded frame
        data["minute"] += h * 60
        observations.append(data)
    full = pd.concat(observations, ignore_index=True)
    truth = pd.read_parquet(OUT / "vicar" / "from_0h" / "first_alerts.parquet").query(
        'line == "DU145" and model == "relative" and overlap == .6'
    )
    base = truth[KEY]
    full = full.merge(base, on=KEY, validate="many_to_one")
    rows = []
    for mode in ["native", "background_subtracted"]:
        x = full.copy()
        if mode == "background_subtracted":
            net = x.hoechst_nuc_mean - x.field_background
            x["hoechst_nuc_mean"] = net.where(net > 0)
        base_values = x[x.minute == 0][KEY + ["area", "hoechst_nuc_mean"]]
        x = x.merge(base_values, on=KEY, suffixes=("", "_initial"), validate="many_to_one")
        x["small"] = x.area < 0.5 * x.area_initial
        x["bright"] = x.hoechst_nuc_mean > 2 * x.hoechst_nuc_mean_initial
        x["crossed"] = x.small & x.bright
        onset = x.loc[x.crossed].groupby(KEY).minute.min().rename("crossing")
        joined = truth.merge(onset, on=KEY, how="left", validate="one_to_one")
        deaths = joined.death_type.isin([1, 2]) & joined.death_minute.between(0, 1080)
        rows.append(
            dict(
                line="DU145",
                intensity=mode,
                baseline_tracks=len(joined),
                measured_at_18h=len(x[x.minute == 1080].dropna(subset=["hoechst_nuc_mean"])),
                ever_area_halved=x.groupby(KEY).small.any().sum(),
                ever_intensity_doubled=x.groupby(KEY).bright.any().sum(),
                measured_crossings=joined.crossing.notna().sum(),
                known_deaths_by_18h=deaths.sum(),
                crossed_by_annotated_death=(deaths & (joined.crossing <= joined.death_minute)).sum(),
            )
        )
    return pd.DataFrame(rows)


def main():
    rows = []
    for start in [0, 6, 12]:
        directory = OUT / "vicar" / f"from_{start}h"
        records = pd.read_parquet(directory / "tracks_overlap60.parquet")
        raw_cells = pd.read_parquet(directory / "first_alerts.parquet").query(
            'overlap == .6 and model == "relative"'
        )
        for mode in ["native", "background_subtracted"]:
            x = records.copy()
            if mode == "background_subtracted":
                net = x.hoechst_nuc_mean - x.field_background
                x["hoechst_nuc_mean"] = net.where(net > 0)
            scored, _ = replay(x, load_model(RELATIVE_MODEL))
            scored = scored.merge(
                raw_cells[KEY + ["death_minute", "death_type", "line"]], on=KEY, validate="one_to_one"
            )
            components = component_counts(x, scored, start)
            scored = scored.merge(components, on=KEY, how="left", validate="one_to_one")
            for line, g in scored.groupby("line"):
                valid = g[g.valid_baseline]
                death = valid.death_type.isin([1, 2]) & (valid.death_minute - start * 60).between(0, 360)
                info = summarize(g)
                assert valid.crossed.sum() == info["measured_crossings"]
                if mode == "native":
                    ref = raw_cells[raw_cells.line == line].set_index(KEY).sort_index()
                    pd.testing.assert_series_equal(
                        g.set_index(KEY).sort_index().first_alert_minute, ref.first_alert_minute
                    )
                obs = x[x.line == line]
                rows.append(
                    dict(
                        start_hour=start,
                        line=line,
                        intensity=mode,
                        **info,
                        median_background=obs[["field", "minute", "field_background"]]
                        .drop_duplicates()
                        .field_background.median(),
                        median_baseline_native_intensity=records.loc[
                            (records.line == line) & (records.minute == 0), "hoechst_nuc_mean"
                        ].median(),
                        ever_area_halved=int(valid.small.sum()),
                        ever_intensity_doubled=int(valid.bright.sum()),
                        annotated_deaths=int(death.sum()),
                        observed_near_death=int(valid.loc[death, "observed_near_death"].sum()),
                        death_warned_30_to_60=int(
                            (
                                death
                                & (valid.death_minute - start * 60 - valid.first_alert_minute).between(30, 60)
                            ).sum()
                        ),
                    )
                )
    cumulative_du145().to_csv(ROOT / "results/tables/vicar_cumulative_markers.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/vicar_marker_components.csv", index=False)


if __name__ == "__main__":
    main()
