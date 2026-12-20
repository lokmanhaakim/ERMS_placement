"""Reproduce the Chapter 4.7 ERA5 district-risk run through the dashboard engine.

This script imports the six existing Multi-Dispersion ERA5 archives.  It does
not execute HYSPLIT.  The dashboard's 10,000 kB CDUMP quality gate and complete
2022--2024 daily schedule denominator are retained.
"""

import base64
import csv
import gzip
import json
import os
from pathlib import Path

import weatherDashboardApp as dashboard


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Chapter_4_7_ERA5_Risk_Results"
OUT.mkdir(parents=True, exist_ok=True)

NPP_FOLDERS = [
    "Changjiang/ERA5",
    "Fuqing/ERA5",
    "LingAo/ERA5",
    "Fangchenggang/ERA5",
    "Kudankulam/ERA5",
    "Madras/ERA5",
]


def save_data_image(value, filename):
    if not value:
        return None
    payload = value.split(",", 1)[1] if "," in value else value
    path = OUT / filename
    path.write_bytes(base64.b64decode(payload))
    return str(path)


def write_rows(filename, rows, fields=None):
    path = OUT / filename
    rows = list(rows or [])
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def main():
    # Prevent state from an earlier dashboard session being mixed into this run.
    dashboard._MULTI_SOURCE_RISK.clear()
    dashboard._MULTI_CACHE.pop("last", None)

    result = dashboard.run_multi_dispersion(
        19.460, 108.900, "Six selected NPPs", "Malaysia",
        "2022010100", "2024123100",
        every_h=24, run_hours=120, source="ERA5",
        max_runs=10000,
        import_data=True,
        import_folders=NPP_FOLDERS,
        min_import_file_kb=10000.0,
        relate_weather=False,
        risk_weight_frequency=0.40,
        risk_weight_dose=0.10,
        risk_weight_population=0.40,
        erms_strategy="existing_add",
        erms_include_j3=True,
    )
    if not result.get("ok"):
        raise RuntimeError(result.get("error") or "Dashboard analysis failed")

    # Event-level district summaries are deliberately cache-only in the web
    # application because returning them through JSON would make the dashboard
    # response unnecessarily large.  Persist one compressed audit index here so
    # Chapters 4.5--4.7 can bootstrap and perform holdout tests without rereading
    # every CDUMP archive.
    event_records = (dashboard._MULTI_CACHE.get("last") or {}).get(
        "event_district_records") or []
    with gzip.open(OUT / "event_district_robustness_index.json.gz", "wt",
                   encoding="utf-8") as handle:
        json.dump(event_records, handle, ensure_ascii=False, separators=(",", ":"),
                  default=str)

    vulnerability = result.get("vuln") or []
    write_rows(
        "Table_4_7_1_All_coordinate_district_risk.csv",
        vulnerability,
        ["di", "name", "state", "lat", "lon", "freq", "max_dose",
         "freq_norm", "dose_norm", "population_norm",
         "combined_freq_norm", "combined_dose_norm", "source_risk",
         "population", "nearest_erms", "nearest_km", "covered",
         "vulnerability"],
    )
    write_rows("Table_4_7_2_Existing_ERMS_performance.csv",
               result.get("existing_erms_analysis") or [])
    write_rows("Table_4_7_3_Suggested_ERMS_locations.csv",
               result.get("suggested") or [])
    write_rows("Table_4_7_NPP_contribution.csv",
               result.get("npp_comparison") or [])

    save_data_image(result.get("vuln_fig"),
                    "Figure_4_7_1_District_risk_and_existing_ERMS.png")
    save_data_image((result.get("district_metric_figs") or {}).get("risk_index"),
                    "Figure_4_7_1_District_risk_index.png")
    save_data_image(result.get("existing_erms_fig"),
                    "Figure_4_7_2_Existing_ERMS_performance.png")
    save_data_image(result.get("existing_erms_no_redundancy_fig"),
                    "Figure_4_7_2_Existing_ERMS_without_redundancy.png")
    save_data_image(result.get("objective_fig"),
                    "Figure_4_7_3_Objective_function_vs_detector_number.png")

    opt = result.get("risk_opt") or {}
    compact = {
        "method": "weatherDashboardApp.run_multi_dispersion",
        "hysplit_rerun": False,
        "folders": NPP_FOLDERS,
        "period": {"start": "2022-01-01 00:00 UTC",
                   "end": "2024-12-31 00:00 UTC", "interval_h": 24},
        "quality_gate_kb": 10000.0,
        "district_risk_weights": result.get("district_risk_weights"),
        "n_planned_dates_per_npp": result.get("n_planned_dates"),
        "frequency_denominator": result.get("frequency_denominator"),
        "n_files_loaded": result.get("n_runs"),
        "event_records_indexed": len(event_records),
        "n_reaching": result.get("n_reach"),
        "import_data": result.get("import_data"),
        "n_risk_coordinates": len(vulnerability),
        "existing_erms_summary": result.get("existing_erms_summary"),
        "optimization": {
            "strategy": opt.get("strategy"),
            "weights": opt.get("weights"),
            "before": opt.get("before"),
            "after": opt.get("after"),
            "n_selected": len(result.get("suggested") or []),
        },
        "performance": result.get("performance"),
    }
    with (OUT / "Chapter_4_7_run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(compact, handle, indent=2, ensure_ascii=False, default=str)

    print(json.dumps(compact, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
