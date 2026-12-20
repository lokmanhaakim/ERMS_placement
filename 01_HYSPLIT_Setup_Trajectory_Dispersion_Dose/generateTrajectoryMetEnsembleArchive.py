"""Generate and analyse a date-matched HYSPLIT trajectory meteorological ensemble.

The legacy archive ``<NPP>/TDUMP`` is retained as ERA5.  New members are saved
under ``<NPP>/GDAS/TDUMP`` and ``<NPP>/NCEP/TDUMP``.  Every operation is
resumable: a valid full/near-full TDUMP is skipped and run status is appended to
an on-disk manifest.  Analysis streams one launch date at a time and uses the
same trajectory-pair metrics as the dashboard Run Ensemble section.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import threading
import time
from typing import Iterable

import numpy as np

import trajectoryHysplit as TRAJ
import weatherDashboardApp as APP


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "cluster_output" / "Trajectory_TXT"
OUTPUT = ROOT / "trajectory_analysis_output" / "meteorological_ensemble_2022_2024"
WORKING = Path(APP.HYSPLIT_WORKING)
CONTROL = Path(APP.HYSPLIT_CONTROL)
SETUP = Path(APP.SETUP_CFG)
EXE = Path(APP.HYSPLIT_EXE)
SOURCES = ("ERA5", "GDAS", "NCEP")
GENERATED_SOURCES = ("GDAS", "NCEP")
NPP_FOLDERS = ("Changjiang", "Fangchenggang", "Fuqing",
               "Kudankulam", "Ling_Ao", "Madras")
RUN_HOURS = 120
EXPECTED_POINTS = RUN_HOURS + 1
MIN_ACCEPTED_POINTS = 115
WORKER_ROOT = ROOT / "scratch" / "trajectory_ensemble_workers"
TABLE_FIELDS = [
    "npp", "start_utc", "available_datasets",
    "parallelism_era5_gdas", "parallelism_era5_ncep",
    "parallelism_gdas_ncep", "parallelism_three_dataset",
]
for _source in SOURCES:
    _key = _source.lower()
    TABLE_FIELDS.extend([
        f"{_key}_direction_angle_deg", f"{_key}_dominant_direction",
        f"{_key}_distance_from_source_km", f"{_key}_mean_wind_speed_ms",
        f"{_key}_std_wind_speed_ms", f"{_key}_mean_wdir_deg",
        f"{_key}_circular_std_wdir_deg", f"{_key}_relevancy",
        f"{_key}_nearest_malaysia_km", f"{_key}_endpoint_malaysia_km",
    ])
TABLE_FIELDS.extend(["relevancy_unanimous", "season", "year"])


def log(message: str) -> None:
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def archive_path(npp: str, source: str, stamp: str) -> Path:
    filename = stamp[:8] + "_" + stamp[8:10] + ".txt"
    if source == "ERA5":
        return ARCHIVE / npp / "TDUMP" / filename
    return ARCHIVE / npp / source / "TDUMP" / filename


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        rows = TRAJ.clean_tdump(TRAJ.parse_tdump(str(path)))
        rows = sorted(rows, key=lambda row: abs(float(row.get("age_h", 0.0))))
        for row in rows:
            row["trajectory"] = 1
        return rows
    except Exception:
        return []


def is_valid_archive(path: Path) -> bool:
    rows = read_rows(path)
    if len(rows) < MIN_ACCEPTED_POINTS:
        return False
    duration = max(abs(float(row.get("age_h", 0.0))) for row in rows)
    return duration >= 114.0


def source_location(npp: str) -> tuple[float, float, float]:
    candidates = sorted((ARCHIVE / npp / "TDUMP").glob("*.txt"))
    for path in candidates:
        rows = read_rows(path)
        if rows:
            first = min(rows, key=lambda row: abs(float(row.get("age_h", 0.0))))
            return (float(first["latitude"]), float(first["longitude"]),
                    float(first.get("height_m", 10.0) or 10.0))
    raise RuntimeError(f"No readable ERA5 TDUMP found for {npp}.")


def era5_launches(npp: str, start: dt.datetime, end: dt.datetime) -> list[dt.datetime]:
    launches = []
    for path in sorted((ARCHIVE / npp / "TDUMP").glob("*.txt")):
        try:
            launch = dt.datetime.strptime(path.stem, "%Y%m%d_%H")
        except ValueError:
            continue
        if start <= launch <= end and launch.hour in (0, 12):
            launches.append(launch)
    return sorted(set(launches))


def manifest_writer(path: Path):
    exists = path.exists() and path.stat().st_size > 0
    handle = path.open("a", newline="", encoding="utf-8")
    fields = ["recorded_utc", "npp", "source", "start_utc", "status",
              "points", "duration_h", "elapsed_s", "detail", "archive_path"]
    writer = csv.DictWriter(handle, fieldnames=fields)
    if not exists:
        writer.writeheader(); handle.flush()
    return handle, writer


def run_one(npp: str, source: str, launch: dt.datetime,
            lat: float, lon: float, elev: float, template,
            timeout: int, worker_dir: Path | None = None) -> dict:
    stamp = launch.strftime("%Y%m%d%H")
    destination = archive_path(npp, source, stamp)
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if is_valid_archive(destination):
        rows = read_rows(destination)
        return {"status": "skipped_valid", "points": len(rows),
                "duration_h": max(abs(float(r.get("age_h", 0.0))) for r in rows),
                "elapsed_s": time.perf_counter() - started, "detail": "already archived",
                "archive_path": str(destination)}

    end = launch + dt.timedelta(hours=RUN_HOURS)
    met_files = APP.met_files_for(source, launch, end)
    missing = [str(Path(folder) / filename) for folder, filename in met_files
               if not (Path(folder) / filename).is_file()]
    if missing:
        return {"status": "missing_met", "points": 0, "duration_h": 0,
                "elapsed_s": time.perf_counter() - started,
                "detail": "; ".join(missing), "archive_path": str(destination)}

    active_working = worker_dir or WORKING
    active_working.mkdir(parents=True, exist_ok=True)
    active_control = active_working / "CONTROL"
    active_setup = active_working / "SETUP.CFG"
    work_name = f"tdump_archive_{source}_{npp}_{stamp}".replace(" ", "_")
    work_path = active_working / work_name
    try:
        work_path.unlink(missing_ok=True)
        control_text, _ = TRAJ.build_control(
            launch.year, launch.month, launch.day, launch.hour,
            [(lat, lon, elev)], RUN_HOURS, template,
            outfile=work_name, met_files=met_files)
        active_control.write_text(control_text, encoding="utf-8")
        active_setup.unlink(missing_ok=True)
        ok, run_log = TRAJ.run_hysplit(
            str(active_working), str(EXE), timeout=timeout, output_file=work_name)
        if not ok or not work_path.is_file():
            return {"status": "hysplit_failed", "points": 0, "duration_h": 0,
                    "elapsed_s": time.perf_counter() - started,
                    "detail": (run_log or "TDUMP not produced")[-1000:],
                    "archive_path": str(destination)}
        rows = read_rows(work_path)
        duration = (max(abs(float(r.get("age_h", 0.0))) for r in rows)
                    if rows else 0.0)
        if len(rows) < MIN_ACCEPTED_POINTS or duration < 114.0:
            return {"status": "incomplete", "points": len(rows),
                    "duration_h": duration,
                    "elapsed_s": time.perf_counter() - started,
                    "detail": f"required >= {MIN_ACCEPTED_POINTS} points and >=114 h",
                    "archive_path": str(destination)}
        temporary = destination.with_suffix(".tmp")
        shutil.copyfile(work_path, temporary)
        os.replace(temporary, destination)
        return {"status": "generated", "points": len(rows),
                "duration_h": duration, "elapsed_s": time.perf_counter() - started,
                "detail": "", "archive_path": str(destination)}
    except Exception as exc:
        return {"status": "exception", "points": 0, "duration_h": 0,
                "elapsed_s": time.perf_counter() - started,
                "detail": str(exc), "archive_path": str(destination)}
    finally:
        work_path.unlink(missing_ok=True)


def generate(npps: Iterable[str], start: dt.datetime, end: dt.datetime,
             sources: Iterable[str], timeout: int, workers: int) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "trajectory_generation_manifest.csv"
    handle, writer = manifest_writer(manifest_path)
    template = TRAJ.read_control_template(APP.traj_template_path())
    planned = []
    for npp in npps:
        launches = era5_launches(npp, start, end)
        for source in sources:
            planned.extend((npp, source, launch) for launch in launches)
    total = len(planned)
    workers = max(1, min(int(workers), 48))
    log(f"Generation plan: {total:,} NPP/date/dataset runs using {workers} isolated "
        "HYSPLIT worker(s); valid archives will be skipped.")
    generated = skipped = failed = 0
    wall_start = time.perf_counter()
    thread_state = threading.local()
    worker_counter = iter(range(workers))
    worker_counter_lock = threading.Lock()

    def worker_directory() -> Path:
        if not hasattr(thread_state, "directory"):
            with worker_counter_lock:
                worker_no = next(worker_counter)
            directory = WORKER_ROOT / f"worker_{worker_no + 1:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            ascdata = WORKING / "ASCDATA.CFG"
            if ascdata.is_file():
                shutil.copyfile(ascdata, directory / "ASCDATA.CFG")
            thread_state.directory = directory
        return thread_state.directory

    locations = {npp: source_location(npp) for npp in npps}

    def execute(job):
        npp, source, launch = job
        lat, lon, elev = locations[npp]
        return job, run_one(npp, source, launch, lat, lon, elev, template,
                            timeout, worker_dir=worker_directory())

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            # executor.map keeps only a bounded submission window on current
            # Python versions and returns results in deterministic plan order.
            for index, (job, result) in enumerate(executor.map(execute, planned), 1):
                npp, source, launch = job
                status = result["status"]
                if status == "generated": generated += 1
                elif status == "skipped_valid": skipped += 1
                else: failed += 1
                writer.writerow({
                    "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "npp": npp, "source": source,
                    "start_utc": launch.strftime("%Y-%m-%d %H:%M"), **result})
                handle.flush()
                elapsed = time.perf_counter() - wall_start
                rate = index / elapsed if elapsed else 0.0
                eta_h = (total - index) / rate / 3600.0 if rate else float("nan")
                if index == 1 or index % 25 == 0 or status not in ("generated", "skipped_valid"):
                    log(f"{index:,}/{total:,} {npp} {source} {launch:%Y-%m-%d %H} "
                        f"{status}; generated={generated:,}, skipped={skipped:,}, failed={failed:,}; "
                        f"ETA {eta_h:.2f} h")
                if index % 200 == 0:
                    gc.collect()
    finally:
        handle.close()
        # Worker folders contain only transient CONTROL/MESSAGE/ASCDATA files.
        try:
            root_resolved = WORKER_ROOT.resolve()
            scratch_resolved = (ROOT / "scratch").resolve()
            if root_resolved.is_relative_to(scratch_resolved) and WORKER_ROOT.exists():
                shutil.rmtree(WORKER_ROOT)
        except Exception as exc:
            log(f"Transient worker cleanup warning: {exc}")
    log(f"Generation finished: generated={generated:,}, skipped={skipped:,}, failed={failed:,}.")


def season_for(when: dt.datetime) -> str:
    md = (when.month, when.day)
    if md >= (11, 10) or md <= (3, 26):
        return "NEM"
    if md <= (5, 14):
        return "IM1"
    if md <= (9, 24):
        return "SWM"
    return "IM2"


def relevance_label(result: dict) -> str:
    if not result.get("ok"):
        return "Unavailable"
    if result.get("exact"):
        return "Reach"
    if result.get("probable"):
        return "Probable"
    return "Not reach"


def table_row(npp: str, launch: dt.datetime, members: dict[str, list[dict]]) -> dict:
    stamp = launch.strftime("%Y%m%d%H")
    pair_labels = (("ERA5", "GDAS"), ("ERA5", "NCEP"), ("GDAS", "NCEP"))
    indices = {}
    for source_a, source_b in pair_labels:
        if source_a in members and source_b in members:
            metric = APP._trajectory_pair_metrics(members[source_a], members[source_b])
            if metric and metric.get("parallelism_index") is not None:
                indices[source_a + " / " + source_b] = float(metric["parallelism_index"])
    pair_values = [indices.get("ERA5 / GDAS"), indices.get("ERA5 / NCEP"),
                   indices.get("GDAS / NCEP")]
    three_way = float(np.mean(pair_values)) if all(v is not None for v in pair_values) else None
    row = {
        "npp": npp, "start_utc": launch.strftime("%Y-%m-%d %H:%M"),
        "available_datasets": ";".join(source for source in SOURCES if source in members),
        "parallelism_era5_gdas": indices.get("ERA5 / GDAS"),
        "parallelism_era5_ncep": indices.get("ERA5 / NCEP"),
        "parallelism_gdas_ncep": indices.get("GDAS / NCEP"),
        "parallelism_three_dataset": three_way,
        "season": season_for(launch), "year": launch.year,
    }
    labels = []
    bbox = APP.COUNTRY_BBOX["Malaysia"]
    for source in SOURCES:
        key = source.lower(); rows = members.get(source)
        if not rows:
            labels.append("Unavailable")
            continue
        diagnostic = APP._cluster_ensemble_member_diagnostics(rows) or {}
        result = APP.evaluate_focus_trajectory(
            rows, float(rows[0]["latitude"]), float(rows[0]["longitude"]), bbox,
            buffer_km=100.0, angle_buffer_deg=20.0, approach_buffer_km=150.0)
        label = relevance_label(result); labels.append(label)
        row.update({
            f"{key}_direction_angle_deg": diagnostic.get("direction_angle_deg"),
            f"{key}_dominant_direction": diagnostic.get("dominant_direction"),
            f"{key}_distance_from_source_km": diagnostic.get("distance_from_source_km"),
            f"{key}_mean_wind_speed_ms": diagnostic.get("mean_wind_speed_ms"),
            f"{key}_std_wind_speed_ms": diagnostic.get("std_wind_speed_ms"),
            f"{key}_mean_wdir_deg": diagnostic.get("mean_wdir_deg"),
            f"{key}_circular_std_wdir_deg": diagnostic.get("circular_std_wdir_deg"),
            f"{key}_relevancy": label,
            f"{key}_nearest_malaysia_km": result.get("nearest_km"),
            f"{key}_endpoint_malaysia_km": result.get("endpoint_receptor_km"),
        })
    row["relevancy_unanimous"] = (len(labels) == 3 and len(set(labels)) == 1)
    return row


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    if len(a) != len(b) or not a:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    pa = sum(a) / len(a); pb = sum(b) / len(b)
    expected = pa * pb + (1.0 - pa) * (1.0 - pb)
    return ((observed - expected) / (1.0 - expected)
            if expected < 1.0 - 1e-12 else (1.0 if observed == 1.0 else None))


def safe_mean(values) -> float | None:
    vals = [float(v) for v in values if v not in (None, "") and np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def safe_std(values) -> float | None:
    vals = [float(v) for v in values if v not in (None, "") and np.isfinite(float(v))]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None)


def summarize_rows(npp: str, rows: list[dict]) -> dict:
    complete = [r for r in rows if r.get("parallelism_three_dataset") not in (None, "")]
    out = {"npp": npp, "planned_dates": len(rows), "complete_three_dataset": len(complete)}
    for field, label in (("parallelism_era5_gdas", "era5_gdas"),
                         ("parallelism_era5_ncep", "era5_ncep"),
                         ("parallelism_gdas_ncep", "gdas_ncep"),
                         ("parallelism_three_dataset", "three_dataset")):
        out[f"mean_{label}"] = safe_mean(r.get(field) for r in rows)
        out[f"std_{label}"] = safe_std(r.get(field) for r in rows)
    for source in SOURCES:
        field = source.lower() + "_relevancy"
        available = [r[field] for r in rows if r.get(field) not in (None, "", "Unavailable")]
        potential = [value in ("Reach", "Probable") for value in available]
        out[source.lower() + "_available"] = len(available)
        out[source.lower() + "_relevant_events"] = sum(potential)
        out[source.lower() + "_relevant_pct"] = 100.0 * sum(potential) / len(potential) if potential else None
    complete_relevance = [r for r in rows if all(
        r.get(source.lower() + "_relevancy") not in (None, "", "Unavailable")
        for source in SOURCES)]
    out["three_way_relevancy_unanimous_pct"] = (
        100.0 * sum(bool(r.get("relevancy_unanimous")) for r in complete_relevance) /
        len(complete_relevance) if complete_relevance else None)
    for a, b in (("ERA5", "GDAS"), ("ERA5", "NCEP"), ("GDAS", "NCEP")):
        aa = []; bb = []
        for row in complete_relevance:
            aa.append(row[a.lower() + "_relevancy"] in ("Reach", "Probable"))
            bb.append(row[b.lower() + "_relevancy"] in ("Reach", "Probable"))
        out[f"kappa_{a.lower()}_{b.lower()}"] = cohen_kappa(aa, bb)
    return out


def analyse(npps: Iterable[str], start: dt.datetime, end: dt.datetime) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined_path = OUTPUT / "parallelism_and_relevancy_by_launch.csv"
    summaries = []
    all_rows = []
    with combined_path.open("w", newline="", encoding="utf-8") as combined_handle:
        combined_writer = csv.DictWriter(combined_handle, fieldnames=TABLE_FIELDS)
        combined_writer.writeheader()
        for npp in npps:
            launches = era5_launches(npp, start, end)
            rows = []
            log(f"Analysing {npp}: {len(launches):,} matched ERA5 launch dates.")
            for index, launch in enumerate(launches, 1):
                stamp = launch.strftime("%Y%m%d%H")
                members = {source: parsed for source in SOURCES
                           if (parsed := read_rows(archive_path(npp, source, stamp)))}
                row = table_row(npp, launch, members)
                rows.append(row); all_rows.append(row); combined_writer.writerow(row)
                if index % 250 == 0:
                    combined_handle.flush(); gc.collect()
            npp_dir = OUTPUT / npp
            npp_dir.mkdir(parents=True, exist_ok=True)
            with (npp_dir / "parallelism_by_launch.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS)
                writer.writeheader(); writer.writerows(rows)
            plot_records = []
            for row in rows:
                plot_records.append({
                    "start": dt.datetime.strptime(row["start_utc"], "%Y-%m-%d %H:%M").strftime("%Y%m%d%H"),
                    "indices": {
                        "ERA5 / GDAS": row.get("parallelism_era5_gdas"),
                        "ERA5 / NCEP": row.get("parallelism_era5_ncep"),
                        "GDAS / NCEP": row.get("parallelism_gdas_ncep"),
                        "ERA5 + GDAS + NCEP": row.get("parallelism_three_dataset"),
                    },
                })
            if any(record["indices"].get("ERA5 + GDAS + NCEP") is not None
                   for record in plot_records):
                png = APP._plot_cluster_ensemble_parallelism(plot_records, npp.replace("_", " "))
                (npp_dir / "meteorological_ensemble_parallelism.png").write_bytes(png)
            summaries.append(summarize_rows(npp, rows))
            log(f"Analysis complete for {npp}.")

    summary_fields = sorted({key for row in summaries for key in row})
    with (OUTPUT / "consistency_summary_by_npp.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader(); writer.writerows(summaries)

    grouped = {}
    for row in all_rows:
        grouped.setdefault((row["npp"], row["year"], row["season"]), []).append(row)
    seasonal_rows = []
    for (npp, year, season), group in sorted(grouped.items()):
        summary = summarize_rows(npp, group)
        summary.update({"year": year, "season": season})
        seasonal_rows.append(summary)
    seasonal_fields = sorted({key for row in seasonal_rows for key in row})
    with (OUTPUT / "consistency_by_year_and_season.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=seasonal_fields)
        writer.writeheader(); writer.writerows(seasonal_rows)

    metadata = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "archive": str(ARCHIVE), "output": str(OUTPUT),
        "npps": list(npps), "start_utc": start.isoformat(), "end_utc": end.isoformat(),
        "launch_hours": [0, 12], "trajectory_hours": RUN_HOURS,
        "parallelism_method": "weatherDashboardApp._trajectory_pair_metrics",
        "relevancy_method": {
            "country": "Malaysia", "distance_buffer_km": 100,
            "approach_endpoint_km": 150, "angle_buffer_deg": 20,
            "potential_classes": ["Reach", "Probable"],
        },
        "direction_convention": "trajectory bearing TO; WDIR meteorological FROM",
    }
    (OUTPUT / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"Tables saved to {OUTPUT}")


def parse_date(value: str, end: bool = False) -> dt.datetime:
    value = value.strip()
    for fmt in ("%Y-%m-%d %H", "%Y-%m-%d", "%Y%m%d%H", "%Y%m%d"):
        try:
            parsed = dt.datetime.strptime(value, fmt)
            if end and fmt in ("%Y-%m-%d", "%Y%m%d"):
                parsed = parsed.replace(hour=23)
            return parsed
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(f"Invalid date/time: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--npp", nargs="+", default=list(NPP_FOLDERS),
                        choices=NPP_FOLDERS)
    parser.add_argument("--sources", nargs="+", default=list(GENERATED_SOURCES),
                        choices=GENERATED_SOURCES)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--workers", type=int, default=12,
                        help="Isolated parallel HYSPLIT workers (default: 12, maximum: 48).")
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    start = parse_date(args.start)
    end = parse_date(args.end, end=True)
    if end < start:
        start, end = end, start
    if not args.analyse_only:
        generate(args.npp, start, end, args.sources, args.timeout, args.workers)
    if not args.generate_only:
        analyse(args.npp, start, end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
