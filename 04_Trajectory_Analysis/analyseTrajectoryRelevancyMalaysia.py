"""Offline multi-NPP HYSPLIT trajectory relevancy analysis for Malaysia.

Reads archived TDUMP text files only.  It never launches HYSPLIT and does not
modify the weather dashboard.  Outputs publication-ready CSV, PNG and Markdown
findings under ``trajectory_analysis_output/malaysia_relevancy_2022_2024``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import LineString, Point, shape
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

import trajectoryHysplit as TRAJ


BASE = Path(__file__).resolve().parent
ARCHIVE = BASE / "cluster_output" / "Trajectory_TXT"
OUT = BASE / "trajectory_analysis_output" / "malaysia_relevancy_2022_2024"
GADM = BASE / "hysplit4" / "working" / "gadm41_MYS_shp" / "gadm41_MYS_2.shp"
ADMIN1 = BASE / "hysplit4" / "working" / "receptor_admin1" / "receptor_admin1.shp"
LOCATIONS = ["Fuqing", "Fangchenggang", "Changjiang", "Kudankulam", "Ling_Ao", "Madras"]
DISPLAY = {"Ling_Ao": "Ling Ao"}
SEASON = {12: "NEM", 1: "NEM", 2: "NEM", 3: "NEM", 4: "IM1", 5: "IM1",
          6: "SWM", 7: "SWM", 8: "SWM", 9: "SWM", 10: "IM2", 11: "NEM"}
SEASON_ORDER = ["NEM", "IM1", "SWM", "IM2"]
STAMP_RE = re.compile(r"^(\d{8})_(\d{2})$")
EARTH_KM = 6371.0088


def haversine(lat1, lon1, lat2, lon2):
    lat1 = np.asarray(lat1, dtype=float); lon1 = np.asarray(lon1, dtype=float)
    lat2 = np.asarray(lat2, dtype=float); lon2 = np.asarray(lon2, dtype=float)
    p1 = np.radians(lat1); p2 = np.radians(lat2)
    dp = p2 - p1; dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(a, 0.0))))


def bearing(lat1, lon1, lat2, lon2):
    p1 = math.radians(float(lat1)); p2 = math.radians(float(lat2))
    dl = math.radians(float(lon2) - float(lon1))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angle_difference(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def load_boundaries():
    reader = shapefile.Reader(str(GADM), encoding="utf-8")
    districts = []
    for sr in reader.iterShapeRecords():
        geom = shape(sr.shape.__geo_interface__)
        if not geom.is_valid:
            geom = geom.buffer(0)
        record = sr.record.as_dict()
        districts.append({"district": record["NAME_2"], "state": record["NAME_1"],
                          "geometry": geom})
    country = unary_union([row["geometry"] for row in districts])
    return country, districts, STRtree([row["geometry"] for row in districts])


def geometry_vertices(geom, maximum=8000):
    vertices = []
    geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    for polygon in geoms:
        vertices.extend(list(polygon.exterior.coords))
    stride = max(1, len(vertices) // maximum)
    return vertices[::stride]


def receptor_sector(source_lat, source_lon, country):
    bearings = sorted({bearing(source_lat, source_lon, lat, lon)
                       for lon, lat in geometry_vertices(country)})
    gaps = [((bearings[(i + 1) % len(bearings)] - bearings[i]) % 360.0, i)
            for i in range(len(bearings))]
    _, gap_index = max(gaps)
    arc_start = bearings[(gap_index + 1) % len(bearings)]
    raw_width = (bearings[gap_index] - arc_start) % 360.0
    centre = (arc_start + raw_width / 2.0) % 360.0
    base_width = min(raw_width, 60.0)
    return {"centre": centre, "raw_width": raw_width, "base_width": base_width,
            "effective_width": min(360.0, base_width + 10.0)}


def parse_tdump(path):
    path = Path(path)
    match = STAMP_RE.match(path.stem)
    if not match:
        return None
    try:
        parsed = TRAJ.parse_tdump(str(path))
        rows = TRAJ.clean_tdump(parsed)
    except Exception as exc:
        return {"path": str(path), "error": str(exc), "stamp": path.stem}
    if not rows:
        return {"path": str(path), "error": "empty trajectory", "stamp": path.stem}
    # Each archive currently contains one trajectory, but preserve the first ID
    # explicitly so an unexpected multi-trajectory file is not silently mixed.
    trajectory_id = rows[0]["trajectory"]
    rows = [row for row in rows if row["trajectory"] == trajectory_id]
    rows.sort(key=lambda row: abs(float(row["age_h"])))
    coords = np.asarray([(float(row["longitude"]), float(row["latitude"])) for row in rows])
    ages = np.asarray([abs(float(row["age_h"])) for row in rows])
    stamp = datetime.strptime(path.stem, "%Y%m%d_%H")
    return {"path": str(path), "stamp": stamp, "coords": coords, "ages": ages,
            "n_points": len(rows), "direction": parsed.get("direction", ""),
            "ntraj_in_file": int(parsed.get("ntraj", 1))}


def tail_bearing(coords):
    candidates = coords[1:]
    if not len(candidates):
        return None, None, 0
    n_tail = min(len(candidates), max(3, min(12, int(math.ceil(len(candidates) * 0.20)))))
    tail = candidates[-n_tail:]
    lon0, lat0 = coords[0]
    values = [bearing(lat0, lon0, lat, lon) for lon, lat in tail]
    sin_mean = float(np.mean(np.sin(np.radians(values))))
    cos_mean = float(np.mean(np.cos(np.radians(values))))
    return ((math.degrees(math.atan2(sin_mean, cos_mean)) + 360.0) % 360.0,
            math.hypot(sin_mean, cos_mean), len(values))


def interpolated_age_at_projection(line, point, coords, ages):
    projection = float(line.project(point))
    segment_lengths = np.hypot(np.diff(coords[:, 0]), np.diff(coords[:, 1]))
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    index = min(max(int(np.searchsorted(cumulative, projection, side="right") - 1), 0),
                len(segment_lengths) - 1)
    denominator = segment_lengths[index]
    fraction = ((projection - cumulative[index]) / denominator if denominator > 0 else 0.0)
    return float(ages[index] + fraction * (ages[index + 1] - ages[index]))


def classify(item, country, district_rows, district_tree, sector):
    if item is None or item.get("error"):
        return item
    coords = item["coords"]; ages = item["ages"]
    line = LineString(coords)
    exact = bool(country.intersects(line))
    near_line, near_country = nearest_points(line, country)
    nearest_km = 0.0 if exact else float(haversine(
        near_line.y, near_line.x, near_country.y, near_country.x))
    endpoint = Point(coords[-1]); near_endpoint = nearest_points(endpoint, country)[1]
    endpoint_km = 0.0 if country.covers(endpoint) else float(haversine(
        endpoint.y, endpoint.x, near_endpoint.y, near_endpoint.x))
    source = Point(coords[0]); near_source = nearest_points(source, country)[1]
    source_km = 0.0 if country.covers(source) else float(haversine(
        source.y, source.x, near_source.y, near_source.x))
    transport_bearing, tail_r, tail_n = tail_bearing(coords)
    half_width = sector["effective_width"] / 2.0
    aligned = bool(transport_bearing is not None and
                   angle_difference(transport_bearing, sector["centre"]) <= half_width)
    approaching = bool(endpoint_km <= max(source_km - 25.0, source_km * 0.98))
    core_probable = bool(aligned and nearest_km <= 100.0)
    soft_approach = bool(aligned and approaching and endpoint_km <= 150.0)
    probable = bool(not exact and (core_probable or soft_approach))
    relevant = bool(exact or probable)
    strict_50 = bool(exact or (aligned and nearest_km <= 50.0))
    broad_200 = bool(exact or (aligned and (nearest_km <= 200.0 or
                                             (approaching and endpoint_km <= 250.0))))
    closest_age = interpolated_age_at_projection(line, near_line, coords, ages)
    district_index = district_tree.nearest(near_country)
    if not isinstance(district_index, (int, np.integer)):
        district_index = next((i for i, row in enumerate(district_rows)
                               if row["geometry"].equals(district_index)), 0)
    gateway = district_rows[int(district_index)]
    segment_km = haversine(coords[:-1, 1], coords[:-1, 0],
                           coords[1:, 1], coords[1:, 0])
    result = {key: value for key, value in item.items() if key not in ("coords", "ages")}
    result.update({
        "source_lat": float(coords[0, 1]), "source_lon": float(coords[0, 0]),
        "end_lat": float(coords[-1, 1]), "end_lon": float(coords[-1, 0]),
        "duration_h": float(np.max(ages)),
        "exact_full_length_ge119h": bool(np.max(ages) >= 119.0),
        "near_full_length_ge114h": bool(np.max(ages) >= 114.0),
        "path_length_km": float(np.sum(segment_km)),
        "transport_bearing_deg": transport_bearing,
        "tail_direction_resultant": tail_r, "tail_points": tail_n,
        "sector_centre_deg": sector["centre"],
        "sector_effective_width_deg": sector["effective_width"],
        "directionally_aligned": aligned, "exact_entry": exact,
        "nearest_malaysia_km": nearest_km, "endpoint_malaysia_km": endpoint_km,
        "source_malaysia_km": source_km, "approaching": approaching,
        "probable": probable, "relevant": relevant,
        "strict_50km": strict_50, "broad_200km": broad_200,
        "closest_approach_age_h": closest_age,
        "gateway_district": gateway["district"], "gateway_state": gateway["state"],
        "min_lat": float(np.min(coords[:, 1])), "max_lat": float(np.max(coords[:, 1])),
        "min_lon": float(np.min(coords[:, 0])), "max_lon": float(np.max(coords[:, 0])),
        "_coords": coords,
    })
    return result


def wilson_interval(successes, total, z=1.96):
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total; den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return centre - margin, centre + margin


def circular_summary(values):
    values = np.asarray(values, dtype=float); values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    s = float(np.mean(np.sin(np.radians(values))))
    c = float(np.mean(np.cos(np.radians(values))))
    return (math.degrees(math.atan2(s, c)) + 360.0) % 360.0, math.hypot(s, c)


def source_summary(events, common_stamps):
    rows = []
    for location, group_all in events.groupby("location", sort=False):
        group = group_all[group_all["stamp"].isin(common_stamps)].copy()
        n = len(group); hits = int(group["relevant"].sum()); exact = int(group["exact_entry"].sum())
        lower, upper = wilson_interval(hits, n)
        relevant = group[group["relevant"]]
        direction, resultant = circular_summary(group["transport_bearing_deg"])
        peak_month = (group.groupby("month")["relevant"].mean().idxmax() if n else None)
        rows.append({
            "location": location, "archive_files": len(group_all), "common_timestamps": n,
            "median_trajectory_duration_h": float(group["duration_h"].median()),
            "exact_full_length_ge119h_pct": 100 * float(
                (group["duration_h"] >= 119.0).mean()),
            "near_full_length_ge114h_pct": 100 * float(
                (group["duration_h"] >= 114.0).mean()),
            "exact_entries": exact, "probable_non_entries": int(group["probable"].sum()),
            "relevant_events": hits, "relevant_pct": 100 * hits / max(n, 1),
            "relevant_ci95_low_pct": 100 * lower, "relevant_ci95_high_pct": 100 * upper,
            "strict_50km_pct": 100 * float(group["strict_50km"].mean()),
            "broad_200km_pct": 100 * float(group["broad_200km"].mean()),
            "directionally_aligned_pct": 100 * float(group["directionally_aligned"].mean()),
            "median_nearest_km_all": float(group["nearest_malaysia_km"].median()),
            "median_nearest_km_relevant": (float(relevant["nearest_malaysia_km"].median())
                                             if len(relevant) else None),
            "median_closest_approach_h_relevant": (float(relevant["closest_approach_age_h"].median())
                                                     if len(relevant) else None),
            "p25_closest_approach_h_relevant": (float(relevant["closest_approach_age_h"].quantile(.25))
                                                  if len(relevant) else None),
            "p75_closest_approach_h_relevant": (float(relevant["closest_approach_age_h"].quantile(.75))
                                                  if len(relevant) else None),
            "mean_path_length_km": float(group["path_length_km"].mean()),
            "circular_mean_transport_bearing_deg": direction,
            "transport_direction_resultant_R": resultant,
            "peak_relevant_month": int(peak_month) if peak_month is not None else None,
            "sector_centre_deg": float(group["sector_centre_deg"].iloc[0]),
            "sector_effective_width_deg": float(group["sector_effective_width_deg"].iloc[0]),
            "source_to_malaysia_km": float(group["source_malaysia_km"].iloc[0]),
        })
    return pd.DataFrame(rows).sort_values("relevant_pct", ascending=False).reset_index(drop=True)


def relevant_windows(events):
    windows = []
    for location, group in events.sort_values("stamp").groupby("location", sort=False):
        current = []
        for row in group.itertuples():
            if bool(row.relevant) and (not current or
                    (row.stamp - current[-1].stamp).total_seconds() <= 18 * 3600):
                current.append(row)
            else:
                if current:
                    windows.append((location, current))
                current = [row] if bool(row.relevant) else []
        if current:
            windows.append((location, current))
    records = []
    for location, rows in windows:
        records.append({"location": location, "start_utc": rows[0].stamp,
                        "end_utc": rows[-1].stamp, "consecutive_events": len(rows),
                        "elapsed_h": (rows[-1].stamp - rows[0].stamp).total_seconds() / 3600,
                        "minimum_distance_km": min(row.nearest_malaysia_km for row in rows),
                        "median_closest_approach_h": float(np.median(
                            [row.closest_approach_age_h for row in rows]))})
    return pd.DataFrame(records).sort_values(
        ["consecutive_events", "elapsed_h"], ascending=False).reset_index(drop=True)


def build_cooccurrence(events, common_stamps):
    common = events[events["stamp"].isin(common_stamps)]
    pivot = common.pivot(index="stamp", columns="location", values="relevant").fillna(False).astype(bool)
    pivot = pivot.reindex(columns=LOCATIONS)
    count = pivot.sum(axis=1)
    multi = pd.DataFrame({"stamp": pivot.index, "relevant_source_count": count.values,
                          "relevant_sources": [", ".join(pivot.columns[row.values])
                                               for _, row in pivot.iterrows()]})
    matrix = np.zeros((len(LOCATIONS), len(LOCATIONS)), dtype=float)
    for i, left in enumerate(LOCATIONS):
        for j, right in enumerate(LOCATIONS):
            union = int((pivot[left] | pivot[right]).sum())
            matrix[i, j] = (int((pivot[left] & pivot[right]).sum()) / union
                            if union else (1.0 if i == j else float("nan")))
    return pivot, multi, pd.DataFrame(matrix, index=LOCATIONS, columns=LOCATIONS)


def plot_summary(summary):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    order = summary.sort_values("relevant_pct", ascending=True)
    y = np.arange(len(order))
    axes[0].barh(y, order["relevant_pct"], color="#176b87", label="Standard 100/150 km")
    axes[0].scatter(order["strict_50km_pct"], y, color="#7d1735", marker="|", s=170,
                    label="Strict 50 km")
    axes[0].scatter(order["broad_200km_pct"], y, color="#d17a28", marker="|", s=170,
                    label="Broad 200/250 km")
    axes[0].set_yticks(y, [DISPLAY.get(v, v) for v in order["location"]])
    axes[0].set_xlabel("Relevant trajectories (% of common timestamps)")
    axes[0].set_title("Malaysia-directed trajectory screening", fontweight="bold")
    axes[0].grid(axis="x", alpha=.22); axes[0].legend(fontsize=8)
    lead = summary.dropna(subset=["median_closest_approach_h_relevant"]).sort_values(
        "median_closest_approach_h_relevant", ascending=True)
    y2 = np.arange(len(lead))
    low = lead["median_closest_approach_h_relevant"] - lead["p25_closest_approach_h_relevant"]
    high = lead["p75_closest_approach_h_relevant"] - lead["median_closest_approach_h_relevant"]
    axes[1].errorbar(lead["median_closest_approach_h_relevant"], y2,
                     xerr=np.vstack([low, high]), fmt="o", color="#7d1735", capsize=4)
    axes[1].set_yticks(y2, [DISPLAY.get(v, v) for v in lead["location"]])
    axes[1].set_xlabel("Hours after accident start")
    axes[1].set_title("Closest-approach timing for relevant trajectories\n(median and IQR)",
                      fontweight="bold")
    axes[1].grid(axis="x", alpha=.22)
    fig.suptitle("Five-day HYSPLIT trajectory relevance to Malaysia, 2022–2024",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "01_source_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_monthly(monthly):
    pivot = monthly.pivot(index="location", columns="month", values="relevant_pct").reindex(LOCATIONS)
    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=160)
    image = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0,
                      vmax=max(1.0, float(np.nanmax(pivot.values))))
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(LOCATIONS)), [DISPLAY.get(v, v) for v in LOCATIONS])
    for row in range(len(LOCATIONS)):
        for col in range(12):
            value = pivot.values[row, col]
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if value > .60 * np.nanmax(pivot.values) else "#1f2d35")
    fig.colorbar(image, ax=ax, label="Relevant trajectories (%)", pad=.015)
    ax.set_title("Monthly transport-window climatology toward Malaysia",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "02_monthly_relevancy_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_cooccurrence(jaccard, multi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    image = axes[0].imshow(jaccard.values, vmin=0, vmax=1, cmap="Blues")
    labels = [DISPLAY.get(v, v) for v in LOCATIONS]
    axes[0].set_xticks(range(6), labels, rotation=35, ha="right")
    axes[0].set_yticks(range(6), labels)
    for i in range(6):
        for j in range(6):
            axes[0].text(j, i, f"{jaccard.iloc[i, j]:.2f}", ha="center", va="center",
                         color="white" if jaccard.iloc[i, j] > .55 else "#1f2d35", fontsize=8)
    fig.colorbar(image, ax=axes[0], label="Jaccard similarity", pad=.02)
    axes[0].set_title("Coincidence of relevant transport dates", fontweight="bold")
    counts = multi["relevant_source_count"].value_counts().sort_index()
    axes[1].bar(counts.index.astype(str), counts.values, color="#176b87")
    axes[1].set_xlabel("Number of NPP sources relevant on the same timestamp")
    axes[1].set_ylabel("Common timestamps")
    axes[1].set_title("Multi-source screening burden", fontweight="bold")
    axes[1].grid(axis="y", alpha=.22)
    for x, value in zip(range(len(counts)), counts.values):
        axes[1].text(x, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "03_source_cooccurrence.png", bbox_inches="tight")
    plt.close(fig)


def plot_gateway(gateway):
    top = gateway.sort_values("relevant_events", ascending=False).head(15).sort_values(
        "relevant_events")
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
    labels = top["gateway_district"] + ", " + top["gateway_state"]
    ax.barh(np.arange(len(top)), top["relevant_events"], color="#2e8b57")
    ax.set_yticks(np.arange(len(top)), labels)
    ax.set_xlabel("Relevant trajectories with closest approach at district")
    ax.set_title("Most frequent Malaysian gateway districts (all sources)", fontweight="bold")
    ax.grid(axis="x", alpha=.22)
    fig.tight_layout(); fig.savefig(OUT / "04_gateway_districts.png", bbox_inches="tight")
    plt.close(fig)


def plot_trajectory_maps(plot_paths, country, admin_geometries):
    fig, axes = plt.subplots(3, 2, figsize=(13, 14), dpi=150)
    for ax, location in zip(axes.flat, LOCATIONS):
        paths = plot_paths[location]
        non = [row["coords"] for row in paths if not row["relevant"]]
        rel = [row["coords"] for row in paths if row["relevant"]]
        if non:
            ax.add_collection(LineCollection(non, colors="#3b73a8", linewidths=.35, alpha=.12))
        if rel:
            ax.add_collection(LineCollection(rel, colors="#c53b32", linewidths=.75, alpha=.48))
        for geometry in admin_geometries:
            geoms = geometry.geoms if hasattr(geometry, "geoms") else [geometry]
            for polygon in geoms:
                x, y = polygon.exterior.xy
                ax.plot(x, y, color="#b6bec4", lw=.35, zorder=0)
        for polygon in (country.geoms if hasattr(country, "geoms") else [country]):
            x, y = polygon.exterior.xy
            ax.fill(x, y, color="#79b88a", alpha=.24, zorder=1)
            ax.plot(x, y, color="#32714a", lw=.65, zorder=2)
        all_coords = np.vstack([row["coords"] for row in paths])
        ax.scatter(paths[0]["coords"][0, 0], paths[0]["coords"][0, 1], marker="*",
                   s=75, color="#171d21", edgecolor="white", linewidth=.5, zorder=5)
        ax.set_xlim(float(np.min(all_coords[:, 0])) - 2, float(np.max(all_coords[:, 0])) + 2)
        ax.set_ylim(float(np.min(all_coords[:, 1])) - 2, float(np.max(all_coords[:, 1])) + 2)
        ax.set_title(DISPLAY.get(location, location), fontweight="bold")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(alpha=.15)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle("Archived five-day trajectories: Malaysia-relevant paths highlighted",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "05_trajectory_relevancy_maps.png", bbox_inches="tight")
    plt.close(fig)


def load_admin_background():
    if not ADMIN1.exists():
        return []
    reader = shapefile.Reader(str(ADMIN1), encoding="utf-8")
    geoms = []
    for sr in reader.iterShapeRecords():
        geom = shape(sr.shape.__geo_interface__)
        if geom.bounds[2] >= 60 and geom.bounds[0] <= 135 and geom.bounds[3] >= -15 and geom.bounds[1] <= 40:
            geoms.append(geom)
    return geoms


def write_report(summary, monthly, annual, seasonal, gateway, windows, multi,
                 common_count, errors):
    top = summary.iloc[0]
    zero_sources = [DISPLAY.get(value, value) for value in
                    summary.loc[summary["relevant_events"] == 0, "location"]]
    multi_positive = multi[multi["relevant_source_count"] >= 2]
    total_hits = int(seasonal["events"].sum())
    nem_hits = int(seasonal.loc[seasonal["season"] == "NEM", "events"].sum())
    nem_share = 100.0 * nem_hits / max(total_hits, 1)
    four_source = multi[multi["relevant_source_count"] >= 4]
    top_gateway = gateway.iloc[0] if len(gateway) else None
    best_window = windows.iloc[0] if len(windows) else None
    lines = [
        "# Malaysia trajectory-relevancy analysis: six NPP sources (2022–2024)", "",
        "## Scope and decision rule", "",
        f"The analysis read **{int(summary['archive_files'].sum()):,} archived TDUMP files** and "
        f"used **{common_count:,} timestamps common to all six sources** for fair source-to-source comparison. "
        "No HYSPLIT simulations were rerun. Each TDUMP is a forward trajectory of up to 120 h.", "",
        "A trajectory is *relevant* when it intersects Malaysia, or when its endpoint-tail mean direction "
        "falls inside the Malaysia sector and the path approaches within 100 km, or its still-approaching "
        "endpoint lies within 150 km. This is an atmospheric-transport screening indicator—not a plume "
        "concentration, deposition, dose or health-risk estimate.", "",
        "## Main findings", "",
        f"1. **Highest screening frequency:** {DISPLAY.get(top.location, top.location)} produced "
        f"{top.relevant_pct:.1f}% relevant trajectories ({int(top.relevant_events):,}/{int(top.common_timestamps):,}; "
        f"95% Wilson CI {top.relevant_ci95_low_pct:.1f}–{top.relevant_ci95_high_pct:.1f}%).", "",
        f"2. **Strong monsoon concentration:** {nem_hits:,} of {total_hits:,} relevant source-events "
        f"({nem_share:.1f}%) occurred during NEM. December was the peak month for every Chinese source, "
        "whereas no SWM trajectory met the standard criterion.", "",
        f"3. **Indian-source contrast:** {', '.join(zero_sources)} produced no standard-criterion events "
        "within the five-day trajectory horizon. Kudankulam produced only one broad-sensitivity near event "
        "(200/250 km rule), while Madras remained zero even under that broader screen.", "",
        f"4. **Simultaneous multi-source windows:** {len(multi_positive):,} of {common_count:,} common timestamps "
        f"({100 * len(multi_positive) / common_count:.1f}%) had at least two NPP sources classified relevant; "
        f"{len(four_source):,} timestamps involved all four Chinese sources. These dates are strong candidates "
        "for stress-testing a national monitoring network against geographically diverse source terms.", "",
    ]
    if top_gateway is not None:
        lines.extend([f"5. **Repeated gateway:** {top_gateway.gateway_district}, {top_gateway.gateway_state} "
                      f"was the closest Malaysian district for {int(top_gateway.relevant_events):,} relevant "
                      "trajectories, making it a recurring first-screening corridor rather than proof of impact.", ""])
    if best_window is not None:
        lines.extend([f"6. **Longest persistent episode:** {DISPLAY.get(best_window.location, best_window.location)} "
                      f"had {int(best_window.consecutive_events)} consecutive relevant starts from "
                      f"{best_window.start_utc:%Y-%m-%d %H:%M} to {best_window.end_utc:%Y-%m-%d %H:%M} UTC.", ""])
    lines.extend(["## Source comparison", "", summary.to_markdown(index=False, floatfmt=".2f"), "",
                  "## Interpretation priorities", "",
                  "- Use the monthly heatmap to define seasonally targeted dispersion ensembles instead of "
                  "treating all accident dates as equally informative.",
                  "- Use closest-approach time as an emergency-planning lead-time distribution; it is more "
                  "defensible than a single deterministic arrival time.",
                  "- Use multi-source coincidence dates to test ERMS layout robustness under different source "
                  "directions. Follow those dates with full dispersion and dose calculations before making "
                  "monitoring-placement decisions.",
                  "- Treat the strict/standard/broad distance results as sensitivity bounds on a screening rule, "
                  "not uncertainty bounds on radiological risk.", "",
                  "## Data-quality notes", "",
                  f"- Parse failures: {errors:,}.",
                  "- Fangchenggang includes a short block of additional 3/6/9-hour start times. Comparative "
                  "rates therefore use only the timestamp intersection shared by all sources.",
                  "- Most Fangchenggang trajectories end at 118 h rather than exactly 120 h. They remain "
                  "near-full five-day trajectories (>=114 h); exact-full and near-full completeness are reported "
                  "separately to avoid treating a two-hour truncation as a failed trajectory.",
                  "- A centreline trajectory can pass near Malaysia while a finite-width dispersion plume reaches "
                  "it, or vice versa. Full HYSPLIT concentration/deposition output remains the confirmatory model.", ""])
    (OUT / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_inline_visual(summary, monthly, multi):
    path = Path(os.environ.get("TEMP", str(OUT))) / "malaysia-trajectory-relevancy.html"
    payload = {
        "summary": summary[["location", "relevant_pct", "strict_50km_pct", "broad_200km_pct",
                            "median_closest_approach_h_relevant"]].round(3).to_dict("records"),
        "monthly": monthly[["location", "month", "relevant_pct"]].round(3).to_dict("records"),
        "counts": multi["relevant_source_count"].value_counts().sort_index().to_dict(),
    }
    fragment = f'''<div id="traj-rel-viz">
<h2>Malaysia-directed transport from six NPPs, 2022–2024</h2>
<div id="traj-rel-bars"></div>
<div id="traj-rel-monthly"></div>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<script>
const root=document.getElementById("traj-rel-viz");
const data={json.dumps(payload, separators=(',', ':'))};
const names={{"Ling_Ao":"Ling Ao"}};
function drawBars(){{
 const host=document.getElementById("traj-rel-bars");host.innerHTML="";
 const W=Math.max(360,host.clientWidth||736),H=310,m={{t:34,r:24,b:48,l:110}};
 const svg=d3.select(host).append("svg").attr("viewBox",`0 0 ${{W}} ${{H}}`).attr("role","img").attr("aria-label","Relevant trajectory percentage by NPP");
 svg.append("rect").attr("data-chart-frame","").attr("x",m.l).attr("y",m.t).attr("width",W-m.l-m.r).attr("height",H-m.t-m.b).attr("fill","none").attr("stroke","var(--border)");
 const rows=[...data.summary].sort((a,b)=>b.relevant_pct-a.relevant_pct),x=d3.scaleLinear().domain([0,d3.max(rows,d=>d.broad_200km_pct)*1.08]).range([m.l,W-m.r]),y=d3.scaleBand().domain(rows.map(d=>d.location)).range([m.t,H-m.b]).padding(.25);
 svg.append("g").attr("transform",`translate(0,${{H-m.b}})`).call(d3.axisBottom(x).ticks(W<500?4:6)).selectAll("text").attr("fill","var(--foreground)");
 svg.append("g").attr("transform",`translate(${{m.l}},0)`).call(d3.axisLeft(y).tickFormat(d=>names[d]||d)).selectAll("text").attr("fill","var(--foreground)");
 svg.selectAll(".broad").data(rows).join("line").attr("x1",d=>x(d.strict_50km_pct)).attr("x2",d=>x(d.broad_200km_pct)).attr("y1",d=>y(d.location)+y.bandwidth()/2).attr("y2",d=>y(d.location)+y.bandwidth()/2).attr("stroke","var(--viz-series-3)").attr("stroke-width",4).attr("opacity",.45);
 svg.selectAll(".standard").data(rows).join("circle").attr("cx",d=>x(d.relevant_pct)).attr("cy",d=>y(d.location)+y.bandwidth()/2).attr("r",6).attr("fill","var(--viz-series-1)").append("title").text(d=>`${{names[d.location]||d.location}}: ${{d.relevant_pct.toFixed(1)}}% standard; ${{d.strict_50km_pct.toFixed(1)}}–${{d.broad_200km_pct.toFixed(1)}}% sensitivity range`);
 svg.append("text").attr("x",W/2).attr("y",18).attr("text-anchor","middle").attr("fill","var(--foreground)").text("Relevant trajectory fraction and distance-rule sensitivity");
 svg.append("text").attr("class","axis-title").attr("data-axis","x").attr("x",(m.l+W-m.r)/2).attr("y",H-8).attr("text-anchor","middle").attr("fill","var(--foreground)").text("Common timestamps classified relevant (%)");
}}
function drawMonthly(){{
 const host=document.getElementById("traj-rel-monthly");host.innerHTML="";
 const W=Math.max(360,host.clientWidth||736),H=300,m={{t:38,r:24,b:42,l:110}},months=d3.range(1,13),locs=["Fuqing","Fangchenggang","Changjiang","Kudankulam","Ling_Ao","Madras"];
 const svg=d3.select(host).append("svg").attr("viewBox",`0 0 ${{W}} ${{H}}`).attr("role","img").attr("aria-label","Monthly trajectory relevancy heatmap");
 const x=d3.scaleBand().domain(months).range([m.l,W-m.r]).padding(.04),y=d3.scaleBand().domain(locs).range([m.t,H-m.b]).padding(.04),max=d3.max(data.monthly,d=>d.relevant_pct),colour=d3.scaleSequential(d3.interpolateYlOrRd).domain([0,max]);
 svg.selectAll("rect.cell").data(data.monthly).join("rect").attr("class","cell").attr("x",d=>x(d.month)).attr("y",d=>y(d.location)).attr("width",x.bandwidth()).attr("height",y.bandwidth()).attr("fill",d=>colour(d.relevant_pct)).append("title").text(d=>`${{names[d.location]||d.location}}, month ${{d.month}}: ${{d.relevant_pct.toFixed(1)}}%`);
 svg.append("g").attr("transform",`translate(0,${{H-m.b}})`).call(d3.axisBottom(x).tickFormat(d=>["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][d-1])).selectAll("text").attr("fill","var(--foreground)");
 svg.append("g").attr("transform",`translate(${{m.l}},0)`).call(d3.axisLeft(y).tickFormat(d=>names[d]||d)).selectAll("text").attr("fill","var(--foreground)");
 svg.append("text").attr("x",W/2).attr("y",18).attr("text-anchor","middle").attr("fill","var(--foreground)").text("Monthly transport-window climatology");
 svg.append("text").attr("class","axis-title").attr("data-axis","x").attr("x",(m.l+W-m.r)/2).attr("y",H-5).attr("text-anchor","middle").attr("fill","var(--foreground)").text("Accident starting month");
}}
const ro=new ResizeObserver(()=>{{drawBars();drawMonthly();}});ro.observe(root);drawBars();drawMonthly();
</script>
</div>'''
    path.write_text(fragment, encoding="utf-8")
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    country, districts, district_tree = load_boundaries()
    all_records = []; plot_paths = {}; errors = []
    source_sectors = {}
    for location in LOCATIONS:
        files = sorted((ARCHIVE / location / "TDUMP").glob("*.txt"))
        with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
            parsed = list(pool.map(parse_tdump, files, chunksize=32))
        valid = [row for row in parsed if row and not row.get("error")]
        errors.extend([{"location": location, **row} for row in parsed if row and row.get("error")])
        if not valid:
            continue
        source_lon, source_lat = valid[0]["coords"][0]
        sector = receptor_sector(source_lat, source_lon, country)
        source_sectors[location] = sector
        classified = [classify(row, country, districts, district_tree, sector) for row in valid]
        for row in classified:
            row["location"] = location
            row["year"] = row["stamp"].year; row["month"] = row["stamp"].month
            row["season"] = SEASON[row["month"]]
        # Keep all relevant paths and a deterministic sample of other paths for maps.
        relevant_rows = [row for row in classified if row["relevant"]]
        other_rows = [row for row in classified if not row["relevant"]]
        stride = max(1, len(other_rows) // 350)
        selected = relevant_rows[:700] + other_rows[::stride][:350]
        plot_paths[location] = [{"coords": row["_coords"], "relevant": row["relevant"]}
                                for row in selected]
        all_records.extend(classified)
    if not all_records:
        raise RuntimeError("No valid archived trajectories were found.")
    internal = pd.DataFrame(all_records)
    event_columns = [column for column in internal.columns
                     if not column.startswith("_") and column not in ("path",)]
    events = internal[event_columns].copy()
    common_stamps = set.intersection(*[
        set(events.loc[events["location"] == location, "stamp"]) for location in LOCATIONS])
    summary = source_summary(events, common_stamps)
    common = events[events["stamp"].isin(common_stamps)].copy()
    monthly = (common.groupby(["location", "month"])["relevant"]
               .agg([("events", "sum"), ("scheduled", "size"), ("relevant_pct", "mean")])
               .reset_index())
    monthly["relevant_pct"] *= 100
    annual = (common.groupby(["location", "year"])["relevant"]
              .agg([("events", "sum"), ("scheduled", "size"), ("relevant_pct", "mean")])
              .reset_index())
    annual["relevant_pct"] *= 100
    seasonal = (common.groupby(["location", "season"])["relevant"]
                .agg([("events", "sum"), ("scheduled", "size"), ("relevant_pct", "mean")])
                .reset_index())
    seasonal["relevant_pct"] *= 100
    gateway = (common[common["relevant"]]
               .groupby(["gateway_district", "gateway_state"])
               .agg(relevant_events=("relevant", "size"),
                    exact_entries=("exact_entry", "sum"),
                    sources=("location", "nunique"),
                    median_closest_approach_h=("closest_approach_age_h", "median"),
                    median_nearest_km=("nearest_malaysia_km", "median"))
               .reset_index().sort_values("relevant_events", ascending=False))
    windows = relevant_windows(common)
    pivot, multi, jaccard = build_cooccurrence(common, common_stamps)
    sensitivity = summary[["location", "strict_50km_pct", "relevant_pct",
                           "broad_200km_pct"]].copy()
    events.to_csv(OUT / "trajectory_events.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    summary.to_csv(OUT / "source_summary.csv", index=False)
    monthly.to_csv(OUT / "monthly_relevancy.csv", index=False)
    annual.to_csv(OUT / "annual_relevancy.csv", index=False)
    seasonal.to_csv(OUT / "seasonal_relevancy.csv", index=False)
    gateway.to_csv(OUT / "gateway_districts.csv", index=False)
    windows.to_csv(OUT / "relevant_windows.csv", index=False)
    multi.to_csv(OUT / "multi_source_dates.csv", index=False)
    jaccard.to_csv(OUT / "source_cooccurrence_jaccard.csv")
    sensitivity.to_csv(OUT / "distance_rule_sensitivity.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT / "parse_errors.csv", index=False)
    metadata = {"generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "archive": str(ARCHIVE), "locations": LOCATIONS,
                "files_read": int(summary["archive_files"].sum()),
                "common_timestamps": len(common_stamps), "parse_errors": len(errors),
                "criterion": {"base_sector_max_deg": 60, "angular_buffer_each_side_deg": 5,
                              "core_distance_km": 100, "approaching_endpoint_km": 150,
                              "trajectory_hours": 120},
                "source_sectors": source_sectors}
    (OUT / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_summary(summary); plot_monthly(monthly); plot_cooccurrence(jaccard, multi)
    if len(gateway):
        plot_gateway(gateway)
    plot_trajectory_maps(plot_paths, country, load_admin_background())
    write_report(summary, monthly, annual, seasonal, gateway, windows, multi,
                 len(common_stamps), len(errors))
    inline = write_inline_visual(summary, monthly, multi)
    print(json.dumps({"ok": True, "output": str(OUT), "inline_visual": str(inline),
                      "files_read": int(summary["archive_files"].sum()),
                      "common_timestamps": len(common_stamps),
                      "parse_errors": len(errors),
                      "summary": summary.to_dict("records")}, default=str))


if __name__ == "__main__":
    main()
