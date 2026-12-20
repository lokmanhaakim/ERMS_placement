"""Batch HYSPLIT trajectory clustering for Thesis Section 4.4.3.

The script deliberately reuses the official HYSPLIT clustering implementation
already used by ``weatherDashboardApp.py``.  Each NPP-year is clustered as an
independent campaign so cluster membership is not influenced by another source
or year.

Primary archive
---------------
cluster_output/Trajectory_TXT/<NPP>/TDUMP/YYYYMMDD_HH.txt

Outputs
-------
trajectory_analysis_output/hysplit_clustering_2022_2024/
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import re
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import trajectoryCluster as TC
import trajectoryHysplit as TRAJ


BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_ROOT = BASE_DIR / "cluster_output" / "Trajectory_TXT"
OUTPUT_ROOT = (
    BASE_DIR / "trajectory_analysis_output" / "hysplit_clustering_2022_2024"
)
HYSPLIT_EXEC = BASE_DIR / "hysplit4" / "exec"

NPP_FOLDERS = {
    "Changjiang": "Changjiang",
    "Fangchenggang": "Fangchenggang",
    "Fuqing": "Fuqing",
    "Kudankulam": "Kudankulam",
    "Ling Ao": "Ling_Ao",
    "Madras": "Madras",
}
YEARS = (2022, 2023, 2024)

MALAYSIA_BBOX = (0.8, 7.4, 99.6, 119.3)
MALAYSIA_CAPITAL = (3.139, 101.687)

# These are the current trajectory-clustering dashboard settings.  The 100-km
# core buffer is intentionally retained.  The 300-km endpoint approach tolerance
# only applies when the trajectory is also inside the receptor angular sector and
# is still approaching Malaysia at the final endpoint.
ANGULAR_BUFFER_DEG = 10.0
DISTANCE_BUFFER_KM = 100.0
APPROACH_BUFFER_KM = 300.0

TDUMP_NAME = re.compile(r"^(\d{8})_(\d{2})\.txt$")
COMPASS16 = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)


def safe_mean(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def safe_sd(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None


def safe_median(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.median(values)) if values else None


def circular_mean_deg(values):
    values = [float(v) % 360.0 for v in values if v is not None and np.isfinite(float(v))]
    if not values:
        return None
    radians = np.deg2rad(values)
    return float((np.rad2deg(np.arctan2(np.sin(radians).mean(),
                                       np.cos(radians).mean())) + 360.0) % 360.0)


def compass16(angle):
    if angle is None or not np.isfinite(float(angle)):
        return "NA"
    return COMPASS16[int((float(angle) % 360.0) / 22.5 + 0.5) % 16]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dp = p2 - p1
    dl = math.radians(float(lon2) - float(lon1))
    a = (math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) *
         math.sin(dl / 2.0) ** 2)
    return r * 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dl = math.radians(float(lon2) - float(lon1))
    y = math.sin(dl) * math.cos(p2)
    x = (math.cos(p1) * math.sin(p2) -
         math.sin(p1) * math.cos(p2) * math.cos(dl))
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def receptor_sector(src_lat, src_lon, bbox=MALAYSIA_BBOX):
    """Exact dashboard construction: minimum circular sector to bbox perimeter."""
    south, north, west, east = [float(v) for v in bbox]
    if south <= src_lat <= north and west <= src_lon <= east:
        return {"center_deg": 0.0, "width_deg": 360.0,
                "start_deg": 180.0, "end_deg": 180.0}
    samples = []
    for fraction in np.linspace(0.0, 1.0, 17):
        samples.extend(((south, west + fraction * (east - west)),
                        (north, west + fraction * (east - west)),
                        (south + fraction * (north - south), west),
                        (south + fraction * (north - south), east)))
    bearings = sorted({bearing_deg(src_lat, src_lon, lat, lon) % 360.0
                       for lat, lon in samples})
    gaps = [((bearings[(index + 1) % len(bearings)] - bearings[index]) % 360.0,
             index) for index in range(len(bearings))]
    _, gap_index = max(gaps)
    arc_start = bearings[(gap_index + 1) % len(bearings)]
    arc_width = (bearings[gap_index] - arc_start) % 360.0
    center = (arc_start + arc_width / 2.0) % 360.0
    return {"center_deg": center, "width_deg": arc_width,
            "start_deg": arc_start, "end_deg": bearings[gap_index]}


def season_for(date):
    md = (date.month, date.day)
    if md >= (11, 10) or md <= (3, 26):
        return "NEM"
    if (3, 27) <= md <= (5, 14):
        return "IM1"
    if (5, 15) <= md <= (9, 24):
        return "SWM"
    return "IM2"


def parse_one(item):
    launch, path = item
    try:
        rows = sorted(TRAJ.clean_tdump(TRAJ.parse_tdump(str(path))),
                      key=lambda row: abs(float(row["age_h"])))
        return launch, path, rows, None
    except Exception as exc:  # preserve campaign progress if one archive is corrupt
        return launch, path, [], str(exc)


def load_campaign(folder, year, workers=4):
    selected = []
    for entry in os.scandir(folder):
        if not entry.is_file():
            continue
        match = TDUMP_NAME.fullmatch(entry.name)
        if not match or not match.group(1).startswith(str(year)):
            continue
        launch = dt.datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H")
        selected.append((launch, Path(entry.path)))
    selected.sort(key=lambda item: item[0])
    if not selected:
        raise RuntimeError(f"No exact timestamp TDUMP files found in {folder} for {year}.")

    parsed = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as pool:
        for launch, path, rows, error in pool.map(parse_one, selected):
            if rows:
                parsed.append((launch, path, rows))
            else:
                errors.append({"file": str(path), "error": error or "empty"})

    lengths = Counter(len(rows) for _, _, rows in parsed)
    if not lengths:
        raise RuntimeError("No readable trajectory remained after TDUMP parsing.")
    expected_points = max(lengths, key=lambda count: (lengths[count], count))
    complete = [(launch, path, rows) for launch, path, rows in parsed
                if len(rows) == expected_points]
    short = len(parsed) - len(complete)

    rows_by_traj = {}
    starts = {}
    tdump_by_id = {}
    for tid, (launch, path, rows) in enumerate(complete, 1):
        for row in rows:
            row["trajectory"] = tid
        rows_by_traj[tid] = rows
        starts[tid] = launch
        tdump_by_id[tid] = str(path)

    representative = complete[0][2]
    run_hours = int(round(max(abs(float(row.get("age_h", 0.0)))
                              for row in representative)))
    return {
        "rows": rows_by_traj,
        "starts": starts,
        "paths": tdump_by_id,
        "selected": len(selected),
        "readable": len(parsed),
        "complete": len(complete),
        "short": short,
        "parse_errors": errors,
        "expected_points": expected_points,
        "run_hours": run_hours,
    }


def trajectory_metric_rows(campaign, result):
    rows_by_traj = campaign["rows"]
    starts = campaign["starts"]
    labels = result["labels"]
    first_sequence = rows_by_traj[min(rows_by_traj)]
    source = min(first_sequence, key=lambda row: abs(float(row.get("age_h", 0.0))))
    src_lat = float(source["latitude"])
    src_lon = float(source["longitude"])
    sector = receptor_sector(src_lat, src_lon)
    relevance = TC.country_relevancy(
        rows_by_traj, starts, MALAYSIA_CAPITAL[0], MALAYSIA_CAPITAL[1],
        receptor_sector=sector, angular_buffer_deg=ANGULAR_BUFFER_DEG,
        receptor_bbox=MALAYSIA_BBOX, distance_buffer_km=DISTANCE_BUFFER_KM,
        approach_buffer_km=APPROACH_BUFFER_KM,
    )
    relevance_by_id = {int(row["tid"]): row for row in relevance["per"]}

    metrics = []
    for tid, sequence in rows_by_traj.items():
        ordered = sorted(sequence, key=lambda row: abs(float(row.get("age_h", 0.0))))
        path_km = sum(haversine_km(a["latitude"], a["longitude"],
                                   b["latitude"], b["longitude"])
                      for a, b in zip(ordered[:-1], ordered[1:]))
        net_km = haversine_km(ordered[0]["latitude"], ordered[0]["longitude"],
                              ordered[-1]["latitude"], ordered[-1]["longitude"])
        bearing_info = TC.endpoint_mean_transport_bearing(ordered)
        bearing = bearing_info.get("bearing_deg")
        rel = relevance_by_id.get(tid, {})
        launch = starts[tid]
        metrics.append({
            "trajectory_id": tid,
            "start_utc": launch.strftime("%Y-%m-%d %H:%M"),
            "date": launch.strftime("%Y-%m-%d"),
            "hour_utc": launch.hour,
            "season": season_for(launch),
            "month": launch.month,
            "cluster": int(labels[tid]),
            "bearing_deg": None if bearing is None else round(float(bearing), 4),
            "direction": compass16(bearing),
            "path_km": round(path_km, 3),
            "net_displacement_km": round(net_km, 3),
            "nearest_malaysia_km": rel.get("nearest_receptor_km"),
            "endpoint_malaysia_km": rel.get("endpoint_receptor_km"),
            "exact_reach": bool(rel.get("exact_receptor_entry")),
            "probable": bool(rel.get("probable") and not rel.get("exact_receptor_entry")),
            "relevant": bool(rel.get("relevant")),
            "directionally_aligned": bool(rel.get("directionally_aligned")),
            "alignment": rel.get("alignment"),
            "relevance_reason": rel.get("reason", ""),
        })
    return metrics, relevance, (src_lat, src_lon), sector


def persistent_days(metrics):
    by_date = defaultdict(list)
    for row in metrics:
        by_date[row["date"]].append(row)
    records = []
    for date, rows in sorted(by_date.items()):
        by_hour = {int(row["hour_utc"]): row for row in rows}
        if 0 not in by_hour or 12 not in by_hour:
            continue
        a, b = by_hour[0], by_hour[12]
        same = int(a["cluster"]) == int(b["cluster"])
        records.append({
            "date": date,
            "cluster_00": a["cluster"],
            "cluster_12": b["cluster"],
            "persistent": same,
            "persistent_cluster": a["cluster"] if same else "",
            "relevant_00": a["relevant"],
            "relevant_12": b["relevant"],
            "persistent_relevant": bool(same and a["relevant"] and b["relevant"]),
        })
    return records


def summarize_clusters(metrics, result, persistence):
    total = len(metrics)
    total_relevant = sum(bool(row["relevant"]) for row in metrics)
    complete_days = len(persistence)
    summary = []
    for cluster in range(1, int(result["best_k"]) + 1):
        member = [row for row in metrics if int(row["cluster"]) == cluster]
        if not member:
            continue
        bearings = [row["bearing_deg"] for row in member if row["bearing_deg"] is not None]
        direction_counts = Counter(row["direction"] for row in member)
        season_counts = Counter(row["season"] for row in member)
        month_counts = Counter(int(row["month"]) for row in member)
        n_relevant = sum(bool(row["relevant"]) for row in member)
        p_days = [row for row in persistence
                  if row["persistent"] and int(row["persistent_cluster"]) == cluster]
        pr_days = [row for row in p_days if row["persistent_relevant"]]
        summary.append({
            "cluster": cluster,
            "n_trajectories": len(member),
            "occurrence_pct": round(100.0 * len(member) / total, 3),
            "mean_bearing_deg": round(circular_mean_deg(bearings), 3),
            "dominant_direction": direction_counts.most_common(1)[0][0],
            "directional_share_pct": round(
                100.0 * direction_counts.most_common(1)[0][1] / len(member), 3),
            "mean_path_km": round(safe_mean([row["path_km"] for row in member]), 3),
            "sd_path_km": round(safe_sd([row["path_km"] for row in member]), 3),
            "mean_net_km": round(safe_mean([row["net_displacement_km"] for row in member]), 3),
            "sd_net_km": round(safe_sd([row["net_displacement_km"] for row in member]), 3),
            "median_nearest_malaysia_km": round(safe_median(
                [row["nearest_malaysia_km"] for row in member]), 3),
            "minimum_nearest_malaysia_km": round(min(
                float(row["nearest_malaysia_km"]) for row in member
                if row["nearest_malaysia_km"] is not None), 3),
            "n_exact_reach": sum(bool(row["exact_reach"]) for row in member),
            "n_probable": sum(bool(row["probable"]) for row in member),
            "n_relevant": n_relevant,
            "malaysia_relevance_pct": round(100.0 * n_relevant / len(member), 3),
            "contribution_to_relevant_pct": round(
                100.0 * n_relevant / total_relevant, 3) if total_relevant else 0.0,
            "dominant_season": season_counts.most_common(1)[0][0],
            "dominant_season_pct": round(
                100.0 * season_counts.most_common(1)[0][1] / len(member), 3),
            "dominant_month": month_counts.most_common(1)[0][0],
            "persistent_days": len(p_days),
            "persistent_days_pct": round(
                100.0 * len(p_days) / complete_days, 3) if complete_days else 0.0,
            "persistent_relevant_days": len(pr_days),
        })
    return summary


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def plot_cluster_metrics(path, npp, year, cluster_summary):
    clusters = [int(row["cluster"]) for row in cluster_summary]
    occurrence = [float(row["occurrence_pct"]) for row in cluster_summary]
    relevance = [float(row["malaysia_relevance_pct"]) for row in cluster_summary]
    persistent = [int(row["persistent_days"]) for row in cluster_summary]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 8.0), sharex=True)
    x = np.arange(len(clusters))
    width = 0.38
    axes[0].bar(x - width / 2, occurrence, width, color="#315b7d",
                label="Cluster occurrence")
    axes[0].bar(x + width / 2, relevance, width, color="#b24a3a",
                label="Relevance to Malaysia")
    axes[0].set_ylabel("Frequency (%)")
    axes[0].set_title(f"{npp}, {year}: airflow-cluster occurrence and receptor relevance")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=2)
    axes[1].bar(x, persistent, 0.62, color="#4f7b55")
    axes[1].set_ylabel("Persistent days (00 and 12 UTC)")
    axes[1].set_xlabel("HYSPLIT cluster")
    axes[1].set_xticks(x, [f"C{cluster}" for cluster in clusters])
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_run_outputs(run_dir, npp, year, campaign, result, metrics, relevance,
                     source, sector, persistence, cluster_summary, elapsed):
    run_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "trajectory_membership.csv", metrics)
    write_csv(run_dir / "persistent_days.csv", persistence)
    write_csv(run_dir / "cluster_summary.csv", cluster_summary)
    write_csv(run_dir / "delpct.csv", [
        {"k": int(k), "pct_change_tsv": float(value)}
        for k, value in result.get("pct_change", [])
    ])

    (run_dir / "official_hysplit_report.csv").write_text(
        TC.clusters_to_csv(result), encoding="utf-8")
    (run_dir / "all_clusters.png").write_bytes(
        TC.plot_clusters(campaign["rows"], result, base_dir=str(BASE_DIR)))
    (run_dir / "delpct_diagnostic.png").write_bytes(TC.plot_elbow(result))
    (run_dir / "cluster_timeline.png").write_bytes(
        TC.plot_timeline(result["labels"], campaign["starts"], result["best_k"]))
    for cluster in range(1, int(result["best_k"]) + 1):
        (run_dir / f"cluster_{cluster}.png").write_bytes(
            TC.plot_clusters(campaign["rows"], result, base_dir=str(BASE_DIR),
                             focus_cluster=cluster))
    plot_cluster_metrics(run_dir / "cluster_frequency_relevance.png",
                         npp, year, cluster_summary)

    metadata = {
        "npp": npp,
        "year": year,
        "meteorological_archive": "ERA5 / legacy ECMG reference TDUMP archive",
        "method": result.get("method_name"),
        "official_hysplit": bool(result.get("official_hysplit")),
        "selection_rule": result.get("selection_rule"),
        "candidate_criterion_pct": result.get("candidate_criterion_pct"),
        "candidate_k": result.get("candidate_k"),
        "eligible_candidate_k": result.get("eligible_candidate_k"),
        "maximum_clusters": result.get("maximum_clusters"),
        "selected_k": int(result["best_k"]),
        "quality": result.get("quality"),
        "source_lat": source[0],
        "source_lon": source[1],
        "receptor_country": "Malaysia",
        "receptor_bbox": MALAYSIA_BBOX,
        "receptor_sector": sector,
        "angular_buffer_deg": ANGULAR_BUFFER_DEG,
        "distance_buffer_km": DISTANCE_BUFFER_KM,
        "approach_buffer_km": APPROACH_BUFFER_KM,
        "tdump_selected": campaign["selected"],
        "tdump_readable": campaign["readable"],
        "full_length_trajectories": campaign["complete"],
        "short_trajectories_dropped": campaign["short"],
        "parse_error_count": len(campaign["parse_errors"]),
        "trajectory_points": campaign["expected_points"],
        "run_hours": campaign["run_hours"],
        "n_relevant": relevance["n_relevant"],
        "n_exact": relevance["n_exact"],
        "n_probable": relevance["n_probable"],
        "relevance_pct": relevance["pct_relevant"],
        "complete_00_12_days": len(persistence),
        "persistent_days": sum(bool(row["persistent"]) for row in persistence),
        "persistent_relevant_days": sum(
            bool(row["persistent_relevant"]) for row in persistence),
        "elapsed_seconds": round(elapsed, 3),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if campaign["parse_errors"]:
        (run_dir / "parse_errors.json").write_text(
            json.dumps(campaign["parse_errors"], indent=2), encoding="utf-8")
    return metadata


def run_one(npp, folder_name, year, force=False):
    run_dir = OUTPUT_ROOT / folder_name / str(year)
    metadata_path = run_dir / "metadata.json"
    if metadata_path.exists() and not force:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        print(f"SKIP {npp} {year}: completed result already exists", flush=True)
        cluster_rows = list(csv.DictReader(
            (run_dir / "cluster_summary.csv").open(encoding="utf-8-sig")))
        return metadata, cluster_rows

    started = time.perf_counter()
    tdump_dir = ARCHIVE_ROOT / folder_name / "TDUMP"
    print(f"LOAD {npp} {year}: {tdump_dir}", flush=True)
    campaign = load_campaign(tdump_dir, year)
    print(f"CLUSTER {npp} {year}: {campaign['complete']} full-length "
          f"{campaign['run_hours']}-h trajectories", flush=True)
    result = TC.cluster_hysplit_official(
        campaign["rows"], campaign["paths"], campaign["run_hours"],
        str(HYSPLIT_EXEC), str(OUTPUT_ROOT / "_working"), final_k=0,
        timeout=3600,
    )
    if result.get("error"):
        raise RuntimeError(result["error"] + "\n" + result.get("log", ""))
    if not result.get("official_hysplit"):
        raise RuntimeError("Official HYSPLIT clustering was not used.")
    print(f"ANALYZE {npp} {year}: selected k={result['best_k']}", flush=True)
    metrics, relevance, source, sector = trajectory_metric_rows(campaign, result)
    persistence = persistent_days(metrics)
    cluster_summary = summarize_clusters(metrics, result, persistence)
    elapsed = time.perf_counter() - started
    metadata = save_run_outputs(
        run_dir, npp, year, campaign, result, metrics, relevance, source,
        sector, persistence, cluster_summary, elapsed)
    print(f"DONE {npp} {year}: k={result['best_k']}, "
          f"Malaysia relevant={relevance['pct_relevant']:.1f}%, "
          f"persistent days={metadata['persistent_days']} "
          f"({elapsed:.1f} s)", flush=True)
    return metadata, cluster_summary


def read_all_completed():
    metadata = []
    clusters = []
    for npp, folder in NPP_FOLDERS.items():
        for year in YEARS:
            run_dir = OUTPUT_ROOT / folder / str(year)
            meta_path = run_dir / "metadata.json"
            cluster_path = run_dir / "cluster_summary.csv"
            if not meta_path.exists() or not cluster_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            metadata.append(meta)
            with cluster_path.open(encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    row["npp"] = npp
                    row["year"] = year
                    clusters.append(row)
    return metadata, clusters


def aggregate_plots(metadata):
    npps = list(NPP_FOLDERS)
    years = list(YEARS)
    lookup = {(row["npp"], int(row["year"])): row for row in metadata}
    values = {
        "selected_k": np.full((len(npps), len(years)), np.nan),
        "relevance_pct": np.full((len(npps), len(years)), np.nan),
        "persistent_days": np.full((len(npps), len(years)), np.nan),
        "persistent_relevant_days": np.full((len(npps), len(years)), np.nan),
    }
    for i, npp in enumerate(npps):
        for j, year in enumerate(years):
            row = lookup.get((npp, year))
            if not row:
                continue
            for key in values:
                values[key][i, j] = float(row[key])

    figure_spec = (
        ("selected_k", "Optimum number of HYSPLIT clusters", "clusters", ".0f"),
        ("relevance_pct", "Trajectory relevance to Malaysia", "%", ".1f"),
        ("persistent_days", "Persistent airflow days", "days", ".0f"),
        ("persistent_relevant_days", "Persistent Malaysia-relevant days", "days", ".0f"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.0), constrained_layout=True)
    for ax, (key, title, cbar_label, fmt) in zip(axes.flat, figure_spec):
        matrix = values[key]
        image = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")
        for i in range(len(npps)):
            for j in range(len(years)):
                if np.isfinite(matrix[i, j]):
                    ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center",
                            fontsize=9, color="black")
        ax.set_xticks(range(len(years)), years)
        ax.set_yticks(range(len(npps)), npps)
        ax.set_title(title)
        plt.colorbar(image, ax=ax, shrink=0.82, label=cbar_label)
    fig.suptitle("HYSPLIT trajectory-clustering diagnostics by NPP and year", fontsize=14)
    fig.savefig(OUTPUT_ROOT / "Figure_4_4_3_overall_diagnostics.png",
                dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Publication-ready annual montages retain each official HYSPLIT all-cluster
    # map while making the six source locations directly comparable.
    for year in years:
        fig, axes = plt.subplots(3, 2, figsize=(18, 22), constrained_layout=True)
        for ax, (npp, folder) in zip(axes.flat, NPP_FOLDERS.items()):
            image_path = OUTPUT_ROOT / folder / str(year) / "all_clusters.png"
            if image_path.exists():
                ax.imshow(plt.imread(image_path))
                ax.set_title(npp, fontsize=14, fontweight="bold")
            else:
                ax.text(0.5, 0.5, "No completed clustering output",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_title(npp, fontsize=14, fontweight="bold")
            ax.axis("off")
        fig.suptitle(f"Representative HYSPLIT airflow clusters, {year}",
                     fontsize=18, fontweight="bold")
        fig.savefig(OUTPUT_ROOT / f"Figure_4_4_3_cluster_maps_{year}.png",
                    dpi=220, bbox_inches="tight")
        plt.close(fig)


def seasonal_cluster_outputs():
    """Split existing annual memberships by study season without reclustering."""
    seasons = ("NEM", "IM1", "SWM", "IM2")
    summary = []
    detail = []
    for npp, folder in NPP_FOLDERS.items():
        for year in YEARS:
            membership_path = OUTPUT_ROOT / folder / str(year) / "trajectory_membership.csv"
            if not membership_path.exists():
                continue
            with membership_path.open(encoding="utf-8-sig") as handle:
                membership = list(csv.DictReader(handle))
            for season in seasons:
                seasonal = [row for row in membership if row.get("season") == season]
                relevant = [row for row in seasonal if row.get("relevant") == "True"]
                active_clusters = sorted({int(row["cluster"]) for row in seasonal})
                relevant_clusters = sorted({int(row["cluster"]) for row in relevant})
                summary.append({
                    "npp": npp,
                    "year": year,
                    "season": season,
                    "n_trajectories": len(seasonal),
                    "n_active_annual_clusters": len(active_clusters),
                    "active_cluster_ids": ";".join(map(str, active_clusters)),
                    "n_relevant_trajectories": len(relevant),
                    "n_malaysia_relevant_clusters": len(relevant_clusters),
                    "relevant_cluster_ids": ";".join(map(str, relevant_clusters)),
                    "relevance_pct_within_season": round(
                        100.0 * len(relevant) / len(seasonal), 3) if seasonal else 0.0,
                    "n_exact_reach": sum(row.get("exact_reach") == "True"
                                         for row in seasonal),
                    "n_probable": sum(row.get("probable") == "True"
                                      for row in seasonal),
                })
                for cluster in active_clusters:
                    members = [row for row in seasonal if int(row["cluster"]) == cluster]
                    member_relevant = [row for row in members
                                       if row.get("relevant") == "True"]
                    detail.append({
                        "npp": npp,
                        "year": year,
                        "season": season,
                        "cluster": cluster,
                        "n_trajectories": len(members),
                        "share_of_season_pct": round(
                            100.0 * len(members) / len(seasonal), 3) if seasonal else 0.0,
                        "n_relevant": len(member_relevant),
                        "cluster_relevance_pct": round(
                            100.0 * len(member_relevant) / len(members), 3)
                            if members else 0.0,
                        "n_exact_reach": sum(row.get("exact_reach") == "True"
                                             for row in members),
                        "n_probable": sum(row.get("probable") == "True"
                                          for row in members),
                    })
    write_csv(OUTPUT_ROOT / "cluster_counts_by_npp_year_season.csv", summary)
    write_csv(OUTPUT_ROOT / "cluster_detail_by_npp_year_season.csv", detail)

    row_labels = [f"{npp} {year}" for npp in NPP_FOLDERS for year in YEARS]
    key_order = [(npp, year) for npp in NPP_FOLDERS for year in YEARS]
    lookup = {(row["npp"], int(row["year"]), row["season"]): row for row in summary}
    active = np.full((len(key_order), len(seasons)), np.nan)
    receptor = np.full_like(active, np.nan)
    for i, (npp, year) in enumerate(key_order):
        for j, season in enumerate(seasons):
            row = lookup.get((npp, year, season))
            if row:
                active[i, j] = float(row["n_active_annual_clusters"])
                receptor[i, j] = float(row["n_malaysia_relevant_clusters"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 10), constrained_layout=True)
    for ax, matrix, title in (
            (axes[0], active, "Annual clusters active within each season"),
            (axes[1], receptor, "Clusters containing Malaysia-relevant trajectories")):
        image = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0,
                          vmax=max(8, np.nanmax(matrix)))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center")
        ax.set_xticks(range(len(seasons)), seasons)
        ax.set_yticks(range(len(row_labels)), row_labels)
        ax.set_title(title)
        ax.set_xlabel("Study season")
        plt.colorbar(image, ax=ax, shrink=0.78, label="Number of clusters")
    fig.suptitle("Seasonal representation of annual HYSPLIT clusters", fontsize=15)
    fig.savefig(OUTPUT_ROOT / "Figure_4_4_3_seasonal_cluster_counts.png",
                dpi=240, bbox_inches="tight")
    plt.close(fig)
    return summary, detail


def aggregate_outputs():
    metadata, clusters = read_all_completed()
    if not metadata:
        return
    metadata.sort(key=lambda row: (list(NPP_FOLDERS).index(row["npp"]), row["year"]))
    write_csv(OUTPUT_ROOT / "clustering_summary_by_npp_year.csv", metadata)
    write_csv(OUTPUT_ROOT / "cluster_characteristics_all_runs.csv", clusters)
    aggregate_plots(metadata)
    seasonal_summary, seasonal_detail = seasonal_cluster_outputs()
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "completed_runs": len(metadata),
        "expected_runs": len(NPP_FOLDERS) * len(YEARS),
        "seasonal_summary_rows": len(seasonal_summary),
        "seasonal_cluster_detail_rows": len(seasonal_detail),
        "method": "Official HYSPLIT cluster.exe + cluslist.exe",
        "source_archive": str(ARCHIVE_ROOT),
        "output_root": str(OUTPUT_ROOT),
    }
    (OUTPUT_ROOT / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npp", action="append", choices=list(NPP_FOLDERS),
                        help="NPP to process; repeat for more than one. Default: all.")
    parser.add_argument("--year", action="append", type=int, choices=YEARS,
                        help="Year to process; repeat for more than one. Default: all.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite completed NPP-year analyses.")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        selected_npps = args.npp or list(NPP_FOLDERS)
        selected_years = args.year or list(YEARS)
        failures = []
        total = len(selected_npps) * len(selected_years)
        current = 0
        for npp in selected_npps:
            folder = NPP_FOLDERS[npp]
            for year in selected_years:
                current += 1
                print(f"\n[{current}/{total}] {npp} {year}", flush=True)
                try:
                    run_one(npp, folder, year, force=args.force)
                except Exception as exc:
                    failures.append({"npp": npp, "year": year, "error": str(exc)})
                    print(f"FAILED {npp} {year}: {exc}", flush=True)
        if failures:
            (OUTPUT_ROOT / "failures.json").write_text(
                json.dumps(failures, indent=2), encoding="utf-8")
    aggregate_outputs()
    print(f"\nOutputs: {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
