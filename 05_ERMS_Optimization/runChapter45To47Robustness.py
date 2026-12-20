"""Archive-only robustness workflow for Thesis Chapters 4.5--4.7.

Prerequisite
------------
Run ``runChapter47Era5Risk.py`` once with the current dashboard engine.  It
creates ``event_district_robustness_index.json.gz`` from accepted CDUMP and dose
files.  This script never executes HYSPLIT; all resampling and holdout tests use
that compact, auditable index.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

import weatherDashboardApp as dashboard


ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "Chapter_4_7_ERA5_Risk_Results" / "event_district_robustness_index.json.gz"
OUT = ROOT / "Chapter_4_5_to_4_7_Robustness_Results"
NPP_ORDER = ["Changjiang", "Fuqing", "LingAo", "Fangchenggang", "Kudankulam", "Madras"]
CHINA_NPPS = ["Changjiang", "Fuqing", "LingAo", "Fangchenggang"]
THRESHOLDS = ("0.1T", "T", "10T")
DOSE_LEVELS = (1e-3, 1e-2, 1e-1, 1.0)
SEASONS = ("NEM", "IM1", "SWM", "IM2")
SCHEDULE = pd.date_range("2022-01-01", "2024-12-31", freq="D")
N_PLANNED_PER_NPP = len(SCHEDULE)
N_PLANNED_TOTAL = N_PLANNED_PER_NPP * len(NPP_ORDER)
WORST_DATES = {
    "Changjiang": "2023-01-22", "Fangchenggang": "2022-12-11",
    "Fuqing": "2022-12-20", "LingAo": "2022-12-20",
    "Kudankulam": "2024-09-15", "Madras": "2022-11-20",
}
WEIGHT_SETS = (
    ("Balanced", .45, .45, .10),
    ("Risk-priority", .65, .25, .10),
    ("Detection-priority", .25, .65, .10),
)


def season_for(value):
    date = pd.Timestamp(value); md = (date.month, date.day)
    if md >= (11, 10) or md <= (3, 26): return "NEM"
    if (3, 27) <= md <= (5, 14): return "IM1"
    if (5, 15) <= md <= (9, 24): return "SWM"
    return "IM2"


def safe_quantile(values, q):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if values.size else np.nan


def bootstrap_mean_ci(values, rng, b=2000):
    values = np.asarray(values, dtype=float)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0: return (np.nan, np.nan)
    estimates = np.empty(b)
    for start in range(0, b, 200):
        stop = min(b, start + 200)
        idx = rng.integers(0, len(values), size=(stop - start, len(values)))
        estimates[start:stop] = values[idx].mean(axis=1)
    return tuple(np.quantile(estimates, [.025, .975]))


def write_csv(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    return frame


def load_inputs():
    if not INDEX.exists():
        raise FileNotFoundError(f"Missing {INDEX}. Run runChapter47Era5Risk.py first.")
    with gzip.open(INDEX, "rt", encoding="utf-8") as handle:
        records = json.load(handle)
    districts = dashboard.load_districts()
    centroids = []
    for district in districts:
        lon, lat = dashboard.DIST._centroid(district)
        centroids.append((lat, lon))
    popmap = dashboard.load_population()
    aliases = {"ledang": "tangkak"}
    population = np.asarray([
        float(popmap.get(d["name"].lower(),
                         popmap.get(aliases.get(d["name"].lower(), ""), 0.0)))
        for d in districts], dtype=float)
    zone_table = pd.read_csv(ROOT / "hysplit4" / "working" / "population_district.csv")
    zone_map = {str(row.district).strip().casefold(): str(row.zone).strip()
                for row in zone_table.itertuples() if pd.notna(row.district) and pd.notna(row.zone)}
    zones = [zone_map.get(str(d["name"]).strip().casefold(), "NA") for d in districts]
    return records, districts, np.asarray(centroids), population, zones


def event_arrays(records, n_districts, threshold="T"):
    hits = np.zeros((len(records), n_districts), dtype=bool)
    dose = np.zeros((len(records), n_districts), dtype=float)
    dep = np.zeros((len(records), n_districts), dtype=float)
    conc = np.zeros((len(records), n_districts), dtype=float)
    for row_index, record in enumerate(records):
        for di in (record.get("threshold_metrics", {}).get(threshold, {}).get("districts") or []):
            if 0 <= int(di) < n_districts: hits[row_index, int(di)] = True
        for key, value in (record.get("district_dose_msv") or {}).items():
            if 0 <= int(key) < n_districts: dose[row_index, int(key)] = max(float(value), 0.0)
        for key, value in (record.get("district_dep_max") or {}).items():
            if 0 <= int(key) < n_districts: dep[row_index, int(key)] = max(float(value), 0.0)
        for key, value in (record.get("district_conc_max") or {}).items():
            if 0 <= int(key) < n_districts: conc[row_index, int(key)] = max(float(value), 0.0)
    return hits, dose, dep, conc


def chapter45(records, districts, zones, rng, b):
    event_rows = []
    for record in records:
        start = pd.Timestamp(record["start_utc"])
        base = {"npp": record["npp"], "start_utc": record["start_utc"],
                "year": start.year, "season": season_for(start),
                "global_activity_max": record.get("global_max_conc"),
                "global_activity_p99": record.get("activity_p99"),
                "global_activity_spatial_mean_positive": record.get("activity_spatial_mean_positive"),
                "global_deposition_max": record.get("global_max_dep"),
                "global_deposition_p99": record.get("deposition_p99"),
                "global_deposition_spatial_mean_positive": record.get(
                    "deposition_spatial_mean_positive")}
        for threshold in THRESHOLDS:
            metric = (record.get("threshold_metrics") or {}).get(threshold, {})
            event_rows.append({**base, "threshold": threshold,
                               "reached_malaysia": int(bool(metric.get("reached_receptor"))),
                               "affected_area_global_km2": metric.get("affected_area_global_km2", 0.0),
                               "affected_area_malaysia_km2": metric.get("affected_area_receptor_km2", 0.0),
                               "affected_districts": len(metric.get("districts") or []),
                               "threshold_bq_m3": metric.get("threshold_bq_m3")})
    events = pd.DataFrame(event_rows)
    write_csv("Table_4_5_event_metrics_by_threshold.csv", events)

    # Threshold-sensitive NPP/district/zone rankings retain the full 6,576-slot
    # denominator; absent/failed/filtered dates contribute zero, not removal.
    ranking_rows = []
    district_rows = []
    zone_rows = []
    for threshold in THRESHOLDS:
        part = events[events.threshold == threshold]
        for npp in NPP_ORDER:
            values = part[part.npp == npp]
            ranking_rows.append({
                "threshold": threshold, "entity_type": "NPP", "entity": npp,
                "events_reached": int(values.reached_malaysia.sum()),
                "denominator": N_PLANNED_PER_NPP,
                "frequency": float(values.reached_malaysia.sum() / N_PLANNED_PER_NPP),
                "maximum_activity": float(values.global_activity_max.max()) if len(values) else 0.0,
                "p99_activity_across_events": safe_quantile(values.global_activity_max, .99),
                "spatial_mean_activity_mean": float(values.global_activity_spatial_mean_positive.mean())
                if len(values) else 0.0,
                "maximum_deposition": float(values.global_deposition_max.max()) if len(values) else 0.0,
                "p99_deposition_across_events": safe_quantile(values.global_deposition_max, .99),
                "mean_affected_area_malaysia_km2": float(values.affected_area_malaysia_km2.sum()
                                                         / N_PLANNED_PER_NPP),
                "maximum_affected_area_malaysia_km2": float(
                    values.affected_area_malaysia_km2.max()) if len(values) else 0.0,
            })
        hits, _, _, _ = event_arrays(records, len(districts), threshold)
        counts = hits.sum(axis=0)
        for di, count in enumerate(counts):
            district_rows.append({"threshold": threshold, "district_index": di,
                                  "district": districts[di]["name"],
                                  "state": districts[di]["state"], "zone": zones[di],
                                  "events_reached": int(count), "denominator": N_PLANNED_TOTAL,
                                  "frequency": float(count / N_PLANNED_TOTAL)})
        for zone in sorted(set(zones)):
            indices = [i for i, value in enumerate(zones) if value == zone]
            zone_event = np.any(hits[:, indices], axis=1) if indices else np.zeros(len(records), bool)
            zone_rows.append({"threshold": threshold, "zone": zone,
                              "events_reached": int(zone_event.sum()),
                              "denominator": N_PLANNED_TOTAL,
                              "frequency": float(zone_event.sum() / N_PLANNED_TOTAL)})
    rankings = write_csv("Table_4_5_threshold_NPP_rankings.csv", ranking_rows)
    districts_rank = write_csv("Table_4_5_threshold_district_rankings.csv", district_rows)
    zones_rank = write_csv("Table_4_5_threshold_zone_rankings.csv", zone_rows)

    stability = []
    for entity_type, table, entity_col in (("NPP", rankings, "entity"),
                                            ("district", districts_rank, "district"),
                                            ("zone", zones_rank, "zone")):
        pivot = table.pivot_table(index=entity_col, columns="threshold", values="frequency",
                                  aggfunc="first").fillna(0.0)
        for threshold in ("0.1T", "10T"):
            rho, rho_p = spearmanr(pivot["T"], pivot[threshold])
            tau, tau_p = kendalltau(pivot["T"], pivot[threshold])
            stability.append({"entity_type": entity_type, "reference": "T",
                              "comparison": threshold, "n_entities": len(pivot),
                              "spearman_rho": rho, "spearman_p": rho_p,
                              "kendall_tau": tau, "kendall_p": tau_p,
                              "top_rank_T": pivot["T"].idxmax(),
                              "top_rank_comparison": pivot[threshold].idxmax(),
                              "top_rank_preserved": pivot["T"].idxmax() == pivot[threshold].idxmax()})
    write_csv("Table_4_5_threshold_ranking_stability.csv", stability)

    # Common-date (balanced) subset. All-six is reported even when empty; the
    # four-China comparison is the interpretable secondary subset.
    date_sets = {npp: set(pd.Timestamp(r["start_utc"]).date() for r in records if r["npp"] == npp)
                 for npp in NPP_ORDER}
    balanced_rows = []
    for label, npps in (("all_six_NPPs", NPP_ORDER), ("four_China_NPPs", CHINA_NPPS)):
        common = set.intersection(*(date_sets[npp] for npp in npps)) if npps else set()
        for npp in npps:
            selected = events[(events.npp == npp) & (events.threshold == "T") &
                              events.start_utc.str[:10].isin({str(date) for date in common})]
            balanced_rows.append({"comparison_set": label, "npp": npp,
                                  "n_common_dates": len(common),
                                  "reach_frequency_within_common_dates":
                                      float(selected.reached_malaysia.mean()) if len(common) else np.nan,
                                  "mean_activity": float(selected.global_activity_max.mean())
                                      if len(common) else np.nan,
                                  "mean_deposition": float(selected.global_deposition_max.mean())
                                      if len(common) else np.nan,
                                  "mean_affected_area_malaysia_km2":
                                      float(selected.affected_area_malaysia_km2.mean())
                                      if len(common) else np.nan})
    write_csv("Table_4_5_balanced_common_date_subset.csv", balanced_rows)

    # Planned-date bootstrap: accepted values are mapped to their date and every
    # absent planned day is explicitly zero, matching the frequency denominator.
    bootstrap_rows = []
    for threshold in THRESHOLDS:
        for npp in NPP_ORDER:
            selected = events[(events.npp == npp) & (events.threshold == threshold)].copy()
            selected["date"] = selected.start_utc.str[:10]
            by_date = selected.groupby("date").agg(
                reached=("reached_malaysia", "max"),
                deposition=("global_deposition_max", "max"),
                area=("affected_area_malaysia_km2", "max"))
            planned = pd.DataFrame(index=[d.strftime("%Y-%m-%d") for d in SCHEDULE]).join(by_date).fillna(0.0)
            for metric in ("reached", "deposition", "area"):
                values = planned[metric].to_numpy(float)
                low, high = bootstrap_mean_ci(values, rng, b)
                bootstrap_rows.append({"threshold": threshold, "npp": npp,
                                       "metric": metric, "estimate": float(values.mean()),
                                       "bootstrap_ci95_low": low,
                                       "bootstrap_ci95_high": high,
                                       "planned_dates": len(values), "bootstrap_replicates": b})
    bootstrap = write_csv("Table_4_5_bootstrap_frequency_deposition_area.csv", bootstrap_rows)

    isotope_rows = []
    for record in records:
        start = pd.Timestamp(record["start_utc"])
        for code, metric in (record.get("radionuclides") or {}).items():
            isotope_rows.append({"npp": record["npp"], "start_utc": record["start_utc"],
                                 "season": season_for(start), "radionuclide": code,
                                 "global_max_activity": metric.get("global_max_conc"),
                                 "malaysia_max_activity": metric.get("receptor_max_conc"),
                                 "global_max_deposition": metric.get("global_max_dep"),
                                 "malaysia_max_deposition": metric.get("receptor_max_dep")})
    isotopes = write_csv("Table_4_5_Cs137_I131_separate_metrics.csv", isotope_rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    for ax, metric, ylabel in zip(
            axes, ("frequency", "maximum_deposition", "mean_affected_area_malaysia_km2"),
            ("Plume-reach frequency", "Maximum deposition", "Mean Malaysian area (km²)")):
        pivot = rankings.pivot(index="entity", columns="threshold", values=metric).reindex(NPP_ORDER)
        x = np.arange(len(pivot)); width = .25
        for offset, threshold in enumerate(THRESHOLDS):
            ax.bar(x + (offset - 1) * width, pivot[threshold], width, label=threshold)
        ax.set_xticks(x, [name.replace("Fangchenggang", "Fangcheng-\ngang") for name in pivot.index],
                      rotation=35, ha="right")
        ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False); fig.suptitle(
        "Chapter 4.5 threshold sensitivity (all planned dates retained)", fontweight="bold")
    fig.savefig(OUT / "Figure_4_5_threshold_sensitivity.png", dpi=240)
    plt.close(fig)
    return events, rankings, districts_rank, zones_rank, bootstrap, isotopes


def chapter46(records, districts):
    dose_rows = []
    for record in records:
        location = record.get("dose_maximum_location") or {}
        district_dose = {int(k): float(v) for k, v in (record.get("district_dose_msv") or {}).items()}
        maximum_di = max(district_dose, key=district_dose.get) if district_dose else None
        dose_rows.append({
            "npp": record["npp"], "start_utc": record["start_utc"],
            "season": season_for(record["start_utc"]),
            "maximum_dose_msv": record.get("global_max_dose_msv"),
            "malaysia_maximum_dose_msv": record.get("receptor_max_dose_msv"),
            "grid_positive_p95_msv": record.get("dose_p95_msv"),
            "grid_positive_p99_msv": record.get("dose_p99_msv"),
            "grid_positive_spatial_mean_msv": record.get("dose_spatial_mean_positive_msv"),
            "maximum_lat": location.get("lat"), "maximum_lon": location.get("lon"),
            "district_of_maximum": (districts[maximum_di]["name"] if maximum_di is not None else None),
            **{f"area_ge_{level:g}_mSv_km2": (record.get("dose_area_above_levels_km2") or {}).get(f"{level:g}")
               for level in DOSE_LEVELS},
        })
    dose = pd.DataFrame(dose_rows)
    for column in ("maximum_dose_msv", "malaysia_maximum_dose_msv"):
        dose[column] = pd.to_numeric(dose[column], errors="coerce")
    write_csv("Table_4_6_all_archived_dose_events.csv", dose)

    summary_rows = []; top_rows = []
    for npp in NPP_ORDER:
        part = dose[dose.npp == npp].dropna(subset=["malaysia_maximum_dose_msv"])
        positive = part[part.malaysia_maximum_dose_msv > 0].copy()
        top = positive.nlargest(5, "malaysia_maximum_dose_msv")
        for rank, (_, row) in enumerate(top.iterrows(), 1):
            top_rows.append({"npp": npp, "rank": rank, **row.to_dict()})
        summary_rows.append({
            "npp": npp, "n_dose_events": len(part), "n_positive_malaysia": len(positive),
            "maximum_msv": float(positive.malaysia_maximum_dose_msv.max()) if len(positive) else np.nan,
            "event_p95_msv": safe_quantile(positive.malaysia_maximum_dose_msv, .95),
            "event_p99_msv": safe_quantile(positive.malaysia_maximum_dose_msv, .99),
            "median_top5_lat": safe_quantile(top.maximum_lat, .5),
            "median_top5_lon": safe_quantile(top.maximum_lon, .5),
            **{f"maximum_area_ge_{level:g}_mSv_km2":
               float(pd.to_numeric(part[f"area_ge_{level:g}_mSv_km2"], errors="coerce").max())
               if len(part) else np.nan for level in DOSE_LEVELS},
        })
    write_csv("Table_4_6_1_dose_percentiles_and_area.csv", summary_rows)
    top = write_csv("Table_4_6_1_top_five_release_dates.csv", top_rows)

    # Leave-one-event-out stability of the global NPP/district maximum.
    candidates = []
    for ri, record in enumerate(records):
        for key, value in (record.get("district_dose_msv") or {}).items():
            value = float(value)
            if value > 0:
                candidates.append((ri, record["npp"], int(key), value, record["start_utc"]))
    loo_rows = []
    if candidates:
        baseline = max(candidates, key=lambda item: item[3])
        for removed in sorted({row[0] for row in candidates}):
            remaining = [row for row in candidates if row[0] != removed]
            winner = max(remaining, key=lambda item: item[3]) if remaining else None
            loo_rows.append({"removed_start_utc": records[removed]["start_utc"],
                             "removed_npp": records[removed]["npp"],
                             "baseline_worst_npp": baseline[1],
                             "baseline_worst_district": districts[baseline[2]]["name"],
                             "new_worst_npp": winner[1] if winner else None,
                             "new_worst_district": districts[winner[2]]["name"] if winner else None,
                             "new_maximum_msv": winner[3] if winner else None,
                             "npp_stable": bool(winner and winner[1] == baseline[1]),
                             "district_stable": bool(winner and winner[2] == baseline[2])})
    write_csv("Table_4_6_1_leave_one_event_out_worst_case_stability.csv", loo_rows)

    # Three-met contour IoU is computed only when all three original cumulative
    # dose grids exist. Missing archives are never reconstructed from a table.
    availability = []
    for npp, date in WORST_DATES.items():
        folder_npp = npp
        for met in ("ERA5", "GDAS", "NCEP"):
            path = (ROOT / "dispersion_output" / "Multi_Dispersion_TXT" /
                    folder_npp / met / "Cumulative Dose" / f"{date.replace('-', '')}_00.txt")
            availability.append({"npp": npp, "date": date, "met": met,
                                 "path": str(path), "file_exists": path.is_file(),
                                 "verification_status": ("verified archive available" if path.is_file()
                                                         else "provisional/unverified from archive")})
    available = pd.DataFrame(availability)
    write_csv("Table_4_6_2_three_met_IoU_archive_availability.csv", available)
    iou_rows = []
    for (npp, date), group in available.groupby(["npp", "date"]):
        paths = {row.met: Path(row.path) for row in group.itertuples() if row.file_exists}
        for level in DOSE_LEVELS:
            if len(paths) < 3:
                iou_rows.append({"npp": npp, "date": date, "dose_level_msv": level,
                                 "IoU_three_dataset": np.nan,
                                 "status": "provisional/unverified from archive — one or more grids absent"})
                continue
            sets = []
            for met in ("ERA5", "GDAS", "NCEP"):
                parsed = dashboard.read_archived_cumulative_dose(str(paths[met]), include_grid=True)
                sets.append({(round(float(lat), 4), round(float(lon), 4))
                             for lat, lon, value in zip(parsed["lats"], parsed["lons"], parsed["doses"])
                             if float(value) >= level})
            union = set.union(*sets); intersection = set.intersection(*sets)
            iou_rows.append({"npp": npp, "date": date, "dose_level_msv": level,
                             "IoU_three_dataset": len(intersection) / len(union) if union else np.nan,
                             "intersection_cells": len(intersection), "union_cells": len(union),
                             "status": "verified from three archived grids"})
    write_csv("Table_4_6_2_three_met_spatial_contour_IoU.csv", iou_rows)
    return dose, top, pd.DataFrame(loo_rows), available


def minmax_eligible(values, eligible):
    values = np.asarray(values, dtype=float); out = np.zeros_like(values)
    selected = values[eligible]
    if not selected.size: return out
    lo, hi = selected.min(), selected.max()
    if hi > lo: out[eligible] = (selected - lo) / (hi - lo)
    elif hi > 0: out[eligible] = 1.0
    return out


def risk_from_sample(hits, dose, population, sample_indices=None, denominator=N_PLANNED_TOTAL,
                     weights=(.4, .1, .4)):
    if sample_indices is None:
        sample_hits, sample_dose = hits, dose
    else:
        sample_hits, sample_dose = hits[sample_indices], dose[sample_indices]
    frequency = sample_hits.sum(axis=0) / float(denominator)
    maximum_dose = sample_dose.max(axis=0) if len(sample_dose) else np.zeros(hits.shape[1])
    eligible = frequency > 0
    pn = minmax_eligible(frequency, eligible)
    en = minmax_eligible(maximum_dose, eligible)
    popn = minmax_eligible(population, eligible)
    risk = np.where(eligible, weights[0] * pn + weights[1] * en + weights[2] * popn, 0.0)
    return risk, frequency, maximum_dose, eligible


def objective_components(layout_indices, existing_count, risk, hits, candidate_cover,
                         candidate_dist, existing_candidate_dist, existing_dist,
                         alpha, beta, gamma, include_j3):
    if layout_indices:
        selected_cover = np.any(candidate_cover[np.asarray(layout_indices)], axis=0)
    else:
        selected_cover = np.zeros(candidate_cover.shape[1], bool)
    existing_cover = (np.any(existing_candidate_dist <= objective_components.radius, axis=0)
                      if existing_count else np.zeros(candidate_cover.shape[1], bool))
    covered = existing_cover | selected_cover
    j1 = float(risk[covered].sum() / risk.sum()) if risk.sum() > 0 else 0.0
    detected = np.any(hits[:, covered], axis=1) if len(hits) and covered.any() else np.zeros(len(hits), bool)
    j2 = float(detected.mean()) if len(detected) else 0.0
    j3 = 0.0
    if include_j3 and gamma > 0:
        points = []
        # Existing-existing distances are already known; candidate names cannot
        # trigger the Pengkalan-Chepa/Pulau-Perhentian exclusion.
        penalties = []
        if existing_count:
            names = objective_components.existing_names
            for a in range(existing_count):
                for b in range(a + 1, existing_count):
                    # ``weatherDashboardApp`` renamed this helper from the
                    # British-spelling compatibility name used by the first
                    # robustness prototype.  Use the current dashboard helper
                    # so the station-pair exclusion follows the production
                    # implementation exactly.
                    pair = {dashboard._erms_station_name(names[a]),
                            dashboard._erms_station_name(names[b])}
                    excluded = pair == {dashboard._erms_station_name("Pengkalan Chepa"),
                                        dashboard._erms_station_name("Pulau Perhentian")}
                    if not excluded:
                        penalties.append(max(0.0, (100.0 - existing_dist[a, b]) / 100.0))
            for candidate in layout_indices:
                for distance in existing_candidate_dist[:, candidate]:
                    penalties.append(max(0.0, (100.0 - distance) / 100.0))
        for pos, a in enumerate(layout_indices):
            for b in layout_indices[pos + 1:]:
                penalties.append(max(0.0, (100.0 - candidate_dist[a, b]) / 100.0))
        j3 = 1.0 - float(np.prod(1.0 - np.clip(penalties, 0.0, 1.0))) if penalties else 0.0
    return {"J": alpha * j1 + beta * j2 - gamma * j3,
            "J1": j1, "J2": j2, "J3": j3, "detected": detected,
            "covered": covered}


def optimize_greedy(risk, hits, eligible, candidate_cover, candidate_dist,
                    existing_candidate_dist, existing_dist, n_new=8, alpha=.5,
                    beta=.4, gamma=.1, include_j3=True, radius=100.0,
                    de_novo=False, score_mode="objective"):
    objective_components.radius = radius
    original_existing = objective_components.existing_names
    existing_count = 0 if de_novo else len(original_existing)
    if de_novo:
        existing_candidate_dist = np.empty((0, candidate_cover.shape[1]))
        existing_dist = np.empty((0, 0))
        objective_components.existing_names = []
    selected = []
    for _ in range(n_new):
        best = None; best_score = -np.inf
        for candidate in np.flatnonzero(eligible):
            candidate = int(candidate)
            if candidate in selected: continue
            if selected and np.min(candidate_dist[candidate, selected]) < 100.0: continue
            trial = selected + [candidate]
            if score_mode == "population":
                score = float(optimize_greedy.population[candidate])
            elif score_mode == "risk":
                metric = objective_components(trial, existing_count, risk, hits,
                                              candidate_cover, candidate_dist,
                                              existing_candidate_dist, existing_dist,
                                              1.0, 0.0, 0.0, False)
                score = metric["J1"]
            else:
                metric = objective_components(trial, existing_count, risk, hits,
                                              candidate_cover, candidate_dist,
                                              existing_candidate_dist, existing_dist,
                                              alpha, beta, gamma, include_j3)
                score = metric["J"]
            if score > best_score + 1e-14:
                best_score = score; best = candidate
        if best is None: break
        selected.append(best)
    metric = objective_components(selected, existing_count, risk, hits, candidate_cover,
                                  candidate_dist, existing_candidate_dist, existing_dist,
                                  alpha, beta, gamma, include_j3)
    objective_components.existing_names = original_existing
    return selected, metric


def evaluate_layout(selected, risk, hits, matrices, alpha=.5, beta=.4, gamma=.1,
                    include_j3=True, radius=100.0, de_novo=False):
    candidate_cover, candidate_dist, existing_candidate_dist, existing_dist = matrices
    objective_components.radius = radius
    existing_count = 0 if de_novo else len(objective_components.existing_names)
    return objective_components(selected, existing_count, risk, hits, candidate_cover,
                                candidate_dist, existing_candidate_dist, existing_dist,
                                alpha, beta, gamma, include_j3)


def layout_oos_row(label, train_mask, test_mask, hits, dose, arrivals, population, matrices,
                   districts, n_new=8):
    train_idx = np.flatnonzero(train_mask); test_idx = np.flatnonzero(test_mask)
    train_risk, _, _, eligible = risk_from_sample(
        hits, dose, population, train_idx, denominator=N_PLANNED_TOTAL)
    selected, train_metric = optimize_greedy(
        train_risk, hits[train_idx], eligible, *matrices, n_new=n_new,
        alpha=.5, beta=.4, gamma=.1, include_j3=True, radius=100.0)
    test_risk, _, _, _ = risk_from_sample(hits, dose, population, test_idx,
                                          denominator=N_PLANNED_TOTAL)
    test_metric = evaluate_layout(selected, test_risk, hits[test_idx], matrices)
    test_detected = test_metric["detected"]
    event_max = dose[test_idx].max(axis=1) if len(test_idx) else np.asarray([])
    positive = event_max[event_max > 0]
    high_cut = safe_quantile(positive, .95)
    high = event_max >= high_cut if np.isfinite(high_cut) else np.zeros(len(event_max), bool)
    detected_arrivals = arrivals[test_idx][test_detected]
    detected_arrivals = detected_arrivals[np.isfinite(detected_arrivals)]
    return {"holdout": label, "n_train_events": len(train_idx), "n_test_events": len(test_idx),
            "selected_districts": "; ".join(districts[i]["name"] for i in selected),
            "risk_weighted_coverage": test_metric["J1"],
            "event_detection_rate": test_metric["J2"],
            "median_warning_time_proxy_h": (float(np.median(detected_arrivals))
                                             if detected_arrivals.size else np.nan),
            "warning_time_definition": ("first threshold-qualified receptor arrival among "
                                        "layout-detected events; station-arrival proxy"),
            "missed_high_dose_events": int(np.sum(high & ~test_detected)),
            "high_dose_events": int(high.sum()),
            "objective_train": train_metric["J"], "objective_test": test_metric["J"],
            "objective_degradation": train_metric["J"] - test_metric["J"]}


def chapter47(records, districts, centroids, population, rng, bootstrap_b):
    hits, dose, _, _ = event_arrays(records, len(districts), "T")
    existing = dashboard.load_erms()
    existing_points = np.asarray([(float(row["lat"]), float(row["lon"])) for row in existing])
    objective_components.existing_names = [str(row.get("name") or "") for row in existing]
    optimize_greedy.population = population
    candidate_dist = dashboard._haversine_distance_matrix(centroids, centroids)
    existing_candidate_dist = dashboard._haversine_distance_matrix(existing_points, centroids)
    existing_dist = dashboard._haversine_distance_matrix(existing_points, existing_points)
    matrices_by_radius = {
        radius: (candidate_dist <= radius, candidate_dist,
                 existing_candidate_dist, existing_dist)
        for radius in (50.0, 75.0, 100.0, 150.0)}
    matrices = matrices_by_radius[100.0]

    risk, frequency, maximum_dose, eligible = risk_from_sample(hits, dose, population)
    # Main 1,000-resample placement stability.
    selected_counts = np.zeros(len(districts), dtype=int)
    objective_rows = []
    for rep in range(bootstrap_b):
        sample = rng.integers(0, len(records), size=len(records))
        sample_risk, _, _, sample_eligible = risk_from_sample(
            hits, dose, population, sample, denominator=N_PLANNED_TOTAL)
        selected, metric = optimize_greedy(
            sample_risk, hits[sample], sample_eligible, *matrices, n_new=8,
            alpha=.5, beta=.4, gamma=.1, include_j3=True, radius=100.0)
        selected_counts[selected] += 1
        objective_rows.append({"replicate": rep + 1, "J": metric["J"],
                               "J1": metric["J1"], "J2": metric["J2"], "J3": metric["J3"],
                               "selected": ";".join(map(str, selected))})
        if (rep + 1) % 100 == 0:
            print(f"[ERMS bootstrap {rep + 1}/{bootstrap_b}]", flush=True)
    objective_frame = write_csv("Table_4_7_bootstrap_objective_replicates.csv", objective_rows)
    station_rows = []
    for di, count in enumerate(selected_counts):
        station_rows.append({"district_index": di, "district": districts[di]["name"],
                             "state": districts[di]["state"], "lat": centroids[di, 0],
                             "lon": centroids[di, 1], "selection_count": int(count),
                             "bootstrap_replicates": bootstrap_b,
                             "selection_stability": float(count / bootstrap_b),
                             "robust_core": bool(count / bootstrap_b >= .70),
                             "full_sample_risk_index": risk[di]})
    station_stability = write_csv("Table_4_7_bootstrap_station_selection_stability.csv", station_rows)
    objective_summary = []
    for component in ("J", "J1", "J2", "J3"):
        objective_summary.append({"component": component,
                                  "median": float(objective_frame[component].median()),
                                  "ci95_low": float(objective_frame[component].quantile(.025)),
                                  "ci95_high": float(objective_frame[component].quantile(.975)),
                                  "bootstrap_replicates": bootstrap_b})
    write_csv("Table_4_7_bootstrap_objective_summary.csv", objective_summary)

    # Out-of-sample and leave-group-out evaluation.
    dates = pd.to_datetime([record["start_utc"] for record in records])
    npps = np.asarray([record["npp"] for record in records])
    seasons = np.asarray([season_for(value) for value in dates])
    arrivals = np.asarray([float(record["arrival_h"])
                           if record.get("arrival_h") is not None else np.nan
                           for record in records], dtype=float)
    oos = []
    oos.append(layout_oos_row("train_2022_2023_test_2024", dates.year <= 2023,
                              dates.year == 2024, hits, dose, arrivals, population, matrices, districts))
    for year in (2022, 2023, 2024):
        oos.append(layout_oos_row(f"leave_year_{year}_out", dates.year != year,
                                  dates.year == year, hits, dose, arrivals, population, matrices, districts))
    for npp in NPP_ORDER:
        oos.append(layout_oos_row(f"leave_NPP_{npp}_out", npps != npp, npps == npp,
                                  hits, dose, arrivals, population, matrices, districts))
    for season in SEASONS:
        oos.append(layout_oos_row(f"leave_season_{season}_out", seasons != season,
                                  seasons == season, hits, dose, arrivals, population, matrices, districts))
    oos_frame = write_csv("Table_4_7_out_of_sample_evaluation.csv", oos)

    # Weight-radius-threshold combinations.
    combination_rows = []; combination_sites = []; layouts = []
    for threshold in THRESHOLDS:
        th_hits, th_dose, _, _ = event_arrays(records, len(districts), threshold)
        th_risk, _, _, th_eligible = risk_from_sample(th_hits, th_dose, population)
        for radius, radius_matrices in matrices_by_radius.items():
            for name, raw_alpha, raw_beta, raw_gamma in WEIGHT_SETS:
                for include_j3 in (False, True):
                    gamma = raw_gamma if include_j3 else 0.0
                    total = raw_alpha + raw_beta + gamma
                    alpha, beta, gamma = raw_alpha / total, raw_beta / total, gamma / total
                    selected, metric = optimize_greedy(
                        th_risk, th_hits, th_eligible, *radius_matrices, n_new=8,
                        alpha=alpha, beta=beta, gamma=gamma,
                        include_j3=include_j3, radius=radius)
                    key = f"{threshold}|{radius:g}|{name}|J3={int(include_j3)}"
                    layouts.append((key, set(selected)))
                    detected = metric["detected"].astype(float)
                    boot_j = []
                    for _ in range(500):
                        sample = rng.integers(0, len(detected), len(detected))
                        j2 = detected[sample].mean() if len(detected) else 0.0
                        boot_j.append(alpha * metric["J1"] + beta * j2 - gamma * metric["J3"])
                    combination_rows.append({"configuration": key, "threshold": threshold,
                                             "coverage_radius_km": radius, "weight_set": name,
                                             "include_J3": include_j3,
                                             "alpha": alpha, "beta": beta, "gamma": gamma,
                                             "J": metric["J"], "J1": metric["J1"],
                                             "J2": metric["J2"], "J3": metric["J3"],
                                             "objective_bootstrap_median": float(np.median(boot_j)),
                                             "objective_ci95_low": float(np.quantile(boot_j, .025)),
                                             "objective_ci95_high": float(np.quantile(boot_j, .975)),
                                             "selected": "; ".join(districts[i]["name"] for i in selected)})
                    for rank, di in enumerate(selected, 1):
                        combination_sites.append({"configuration": key, "district_index": di,
                                                  "district": districts[di]["name"], "rank": rank})
    combinations = write_csv("Table_4_7_weight_radius_threshold_robustness.csv", combination_rows)
    sites = write_csv("Table_4_7_weight_radius_threshold_sites.csv", combination_sites)
    site_summary = sites.groupby(["district_index", "district"], as_index=False).agg(
        selected_count=("rank", "size"), median_rank=("rank", "median"))
    site_summary["n_configurations"] = len(layouts)
    site_summary["selection_probability"] = site_summary.selected_count / len(layouts)
    write_csv("Table_4_7_combination_station_selection_probability.csv", site_summary)
    jaccard_rows = []
    for index, (name_a, layout_a) in enumerate(layouts):
        for name_b, layout_b in layouts[index + 1:]:
            union = layout_a | layout_b
            jaccard_rows.append({"configuration_a": name_a, "configuration_b": name_b,
                                 "jaccard": len(layout_a & layout_b) / len(union) if union else 1.0})
    write_csv("Table_4_7_layout_pairwise_Jaccard.csv", jaccard_rows)

    # Consensus: sequentially choose the most stable area and suppress every
    # candidate within 100 km; one missing configuration never removes a site.
    consensus = []
    ordered = site_summary.sort_values(["selection_probability", "median_rank"],
                                       ascending=[False, True])
    for row in ordered.itertuples():
        di = int(row.district_index)
        if consensus and np.min(candidate_dist[di, consensus]) < 100.0: continue
        consensus.append(di)
        if len(consensus) == 8: break

    # Baseline comparisons on full-sample data.
    alpha, beta, gamma = .5, .4, .1
    baseline_rows = []
    existing_metric = evaluate_layout([], risk, hits, matrices, alpha, beta, gamma, True)
    baseline_rows.append({"method": "Existing ERMS only", **{k: existing_metric[k]
                         for k in ("J", "J1", "J2", "J3")}, "n_new": 0})
    random_metrics = []
    eligible_idx = np.flatnonzero(eligible)
    for _ in range(250):
        chosen = []
        for candidate in rng.permutation(eligible_idx):
            if not chosen or np.min(candidate_dist[candidate, chosen]) >= 100.0:
                chosen.append(int(candidate))
            if len(chosen) == 8: break
        random_metrics.append(evaluate_layout(chosen, risk, hits, matrices,
                                              alpha, beta, gamma, True))
    baseline_rows.append({"method": "Random placement (median of 250)",
                          **{key: float(np.median([m[key] for m in random_metrics]))
                             for key in ("J", "J1", "J2", "J3")}, "n_new": 8})
    for method, mode in (("Population-only placement", "population"),
                         ("Risk-only greedy", "risk"),
                         ("Objective greedy", "objective")):
        selected, metric = optimize_greedy(risk, hits, eligible, *matrices, n_new=8,
                                            alpha=alpha, beta=beta, gamma=gamma,
                                            include_j3=True, radius=100.0, score_mode=mode)
        baseline_rows.append({"method": method, **{k: metric[k] for k in ("J", "J1", "J2", "J3")},
                              "n_new": len(selected),
                              "selected": "; ".join(districts[i]["name"] for i in selected)})
    de_novo, metric = optimize_greedy(risk, hits, eligible, *matrices, n_new=20,
                                      alpha=alpha, beta=beta, gamma=gamma,
                                      include_j3=True, radius=100.0, de_novo=True)
    baseline_rows.append({"method": "De novo (20 stations)",
                          **{k: metric[k] for k in ("J", "J1", "J2", "J3")},
                          "n_new": len(de_novo),
                          "selected": "; ".join(districts[i]["name"] for i in de_novo)})

    # Simulated annealing starts from the objective-greedy layout and swaps one
    # district at a time; acceptance follows exp(delta J / temperature).
    current, current_metric = optimize_greedy(risk, hits, eligible, *matrices, n_new=8,
                                               alpha=alpha, beta=beta, gamma=gamma,
                                               include_j3=True, radius=100.0)
    best, best_metric = list(current), current_metric
    for iteration in range(5000):
        temperature = .05 * (1e-3 / .05) ** (iteration / 4999)
        proposal = list(current); position = int(rng.integers(0, len(proposal)))
        replacement = int(rng.choice(eligible_idx))
        others = proposal[:position] + proposal[position + 1:]
        if replacement in others or (others and np.min(candidate_dist[replacement, others]) < 100.0):
            continue
        proposal[position] = replacement
        metric = evaluate_layout(proposal, risk, hits, matrices, alpha, beta, gamma, True)
        delta = metric["J"] - current_metric["J"]
        if delta >= 0 or rng.random() < math.exp(delta / max(temperature, 1e-12)):
            current, current_metric = proposal, metric
            if metric["J"] > best_metric["J"]:
                best, best_metric = list(proposal), metric
    baseline_rows.append({"method": "Simulated annealing",
                          **{k: best_metric[k] for k in ("J", "J1", "J2", "J3")},
                          "n_new": len(best),
                          "selected": "; ".join(districts[i]["name"] for i in best)})
    consensus_metric = evaluate_layout(consensus, risk, hits, matrices, alpha, beta, gamma, True)
    baseline_rows.append({"method": "Consensus robust layout",
                          **{k: consensus_metric[k] for k in ("J", "J1", "J2", "J3")},
                          "n_new": len(consensus),
                          "selected": "; ".join(districts[i]["name"] for i in consensus)})
    baselines = write_csv("Table_4_7_baseline_method_comparison.csv", baseline_rows)
    write_csv("Table_4_7_final_consensus_ERMS.csv", [{"order": order + 1,
              "district_index": di, "district": districts[di]["name"],
              "state": districts[di]["state"], "lat": centroids[di, 0],
              "lon": centroids[di, 1], "selection_probability_across_configurations":
              float(site_summary.set_index("district_index").loc[di, "selection_probability"]),
              "bootstrap_selection_stability": float(station_stability.set_index(
                  "district_index").loc[di, "selection_stability"])}
              for order, di in enumerate(consensus)])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), constrained_layout=True)
    top_stability = station_stability.nlargest(15, "selection_stability").sort_values(
        "selection_stability")
    axes[0].barh(top_stability.district, top_stability.selection_stability, color="#176b87")
    axes[0].axvline(.70, color="#a3213b", ls="--", label="Robust core = 0.70")
    axes[0].set_xlabel("Bootstrap selection stability"); axes[0].legend(frameon=False)
    axes[1].barh(oos_frame.holdout, oos_frame.event_detection_rate, color="#4f7b55")
    axes[1].set_xlabel("Held-out event detection rate")
    axes[2].barh(baselines.method, baselines.J, color="#c17c35")
    axes[2].set_xlabel("Full objective J")
    for ax in axes: ax.grid(axis="x", alpha=.2)
    fig.suptitle("Chapter 4.7 ERMS robustness and generalisation", fontweight="bold")
    fig.savefig(OUT / "Figure_4_7_robustness_summary.png", dpi=240)
    plt.close(fig)
    return station_stability, objective_frame, oos_frame, combinations, baselines


def sha256_file(path, chunk=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block: break
            digest.update(block)
    return digest.hexdigest()


def build_run_manifests(records, checksums=True):
    rows = []
    source_reference = ROOT / "hysplit4" / "working" / "TeradaSourceTerm.xlsx"
    source_hash = sha256_file(source_reference) if checksums and source_reference.exists() else None
    for index, record in enumerate(records, 1):
        cdump = Path(record["cdump_path"])
        parent = cdump.parent.parent
        filename = cdump.name
        cumulative = parent / "Cumulative Dose" / filename
        rate = parent / "Rate Effective Dose" / filename
        for kind, path in (("CDUMP", cdump), ("Cumulative Dose", cumulative),
                           ("Rate Effective Dose", rate)):
            exists = path.is_file()
            rows.append({
                "event_id": index, "npp": record["npp"], "met": record["met"],
                "start_utc": record["start_utc"], "output_type": kind,
                "path": str(path), "exists": exists,
                "size_bytes": path.stat().st_size if exists else None,
                "sha256": sha256_file(path) if checksums and exists else None,
                "source_term_reference": str(source_reference),
                "source_term_reference_sha256": source_hash,
                "source_term_status": "reference available; run-specific linkage not recorded in archive",
                "release_duration_status": "not recoverable from archived output alone",
                "particle_number_status": "not recoverable from archived output alone",
                "grid_status": "0.25 degree inferred from archived coordinate spacing; CONTROL absent",
                "meteorological_files_status": "dataset label ERA5 recorded; exact file list absent",
                "decay_deposition_status": "output fields present; run-specific settings require CONTROL/SETUP",
                "dose_coefficients_status": "not embedded in cumulative-dose TXT",
                "verification_label": ("verified file checksum; configuration partially unverified"
                                       if exists and checksums else
                                       "provisional/unverified from archive"),
            })
        if index % 100 == 0:
            print(f"[manifest {index}/{len(records)}]", flush=True)
    write_csv("Table_run_manifest_all_archived_outputs.csv", rows)


def write_objective_audit(records, common_all_six, iou_available, oos_rows):
    text = f"""# Chapter 4 objective-fulfilment audit

This audit distinguishes analysis completion from evidential completeness.

## Objective (i): dominant atmospheric transport pathways, 2022–2024

**Status: answered with strengthened robustness.** Chapter 4.4 now uses identical common
launch timestamps for ERA5, GDAS and NCEP; reports mean, median, IQR and bootstrap intervals;
tests 50–200 km receptor buffers; separates direct, probable, directional and non-relevant
transport; and quantifies cluster stability using ARI, matched-cluster retention, directional
stability and DELPCT variation. The bootstrap partition is a surrogate stability diagnostic,
not a replacement for official HYSPLIT clustering.

## Objective (ii): dispersion, deposition and radiological consequences

**Status: partially answered from the available archive.** {len(records):,} quality-gated ERA5
events were indexed against 6,576 planned NPP-date slots. Threshold sensitivity, affected area,
99th percentile, spatial mean, bootstrap uncertainty and separate C137/I131 attribution are now
reported. However, the all-six balanced common-date subset contains {common_all_six} date(s), so
an equal-availability comparison of all six NPPs is not supported by the present archive.

## Objective (iii): high-risk regions and worst-case events

**Status: substantially answered but cross-meteorology verification remains incomplete.** Dose
percentiles, top-five events, dose-area thresholds, median top-event location and leave-one-event-
out stability are available. Exact three-dataset contour IoU was verifiable for
{iou_available} NPP worst-date case(s); every absent original grid is labelled
`provisional/unverified from archive` and is not reconstructed from reported maxima.

## Objective (iv): optimal number and placement of additional ERMS

**Status: answered conditionally on the archived scenario ensemble.** The layout is assessed by
1,000 event bootstraps, leave-year/NPP/season-out tests, weight-radius-threshold combinations,
layout Jaccard similarity and comparison with existing, random, population-only, risk-only,
de-novo, simulated-annealing and consensus baselines. There are {oos_rows} holdout tests. The
result demonstrates algorithmic robustness, but physical generalisability remains conditional
on the incomplete dispersion archive and run-setting provenance.

## Overall judgement

The chapter now answers all four objectives at the analytical-framework level. Objectives (ii)
and (iii) must not be described as a complete 2022–2024 six-NPP census unless the missing model
runs and manifests are recovered. The defensible wording is **archive-conditioned ensemble**,
with the planned-date denominator retained and missing outputs made explicit.
"""
    (OUT / "Chapter_4_Objective_Fulfilment_Audit.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=454647)
    parser.add_argument("--bootstrap", type=int, default=1000,
                        help="ERMS bootstrap replicates (study design: 1000).")
    parser.add_argument("--metric-bootstrap", type=int, default=2000)
    parser.add_argument("--skip-checksums", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    records, districts, centroids, population, zones = load_inputs()
    print(f"Loaded {len(records):,} quality-gated archived events", flush=True)
    events, rankings, district_rank, zone_rank, boot45, isotopes = chapter45(
        records, districts, zones, rng, max(500, args.metric_bootstrap))
    dose, top5, loo, availability = chapter46(records, districts)
    stability, objectives, oos, combinations, baselines = chapter47(
        records, districts, centroids, population, rng, max(100, args.bootstrap))
    build_run_manifests(records, checksums=not args.skip_checksums)
    balanced = pd.read_csv(OUT / "Table_4_5_balanced_common_date_subset.csv")
    common_all = int(balanced[balanced.comparison_set == "all_six_NPPs"].n_common_dates.max())
    complete_iou = int(availability.groupby(["npp", "date"]).file_exists.sum().eq(3).sum())
    write_objective_audit(records, common_all, complete_iou, len(oos))
    manifest = {
        "analysis": "Chapters 4.5-4.7 robustness",
        "new_hysplit_runs": 0, "quality_gated_events": len(records),
        "planned_denominator": N_PLANNED_TOTAL,
        "thresholds": list(THRESHOLDS), "dose_levels_msv": list(DOSE_LEVELS),
        "ERMS_bootstrap_replicates": max(100, args.bootstrap),
        "metric_bootstrap_replicates": max(500, args.metric_bootstrap),
        "random_seed": args.seed,
        "checksum_mode": "SHA-256 all archived outputs" if not args.skip_checksums else "skipped",
        "missing_archive_policy": "retain planned denominator; never impute model output",
        "output_directory": str(OUT),
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
