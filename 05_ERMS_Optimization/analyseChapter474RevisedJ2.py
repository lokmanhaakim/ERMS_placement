"""Archive-only Mersing/Ninh-Thuan validation of the revised Chapter 4.7 layout.

The dashboard importer reads existing CDUMP files; HYSPLIT is never executed.
J2 is recomputed conditionally from district-attributable Malaysian reaches.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import weatherDashboardApp as dashboard
import runChapter45To47Robustness as robust
import analyseChapter47RevisedJ2 as revised


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Chapter_4_7_Revised_J2_Results"
SITES = [
    {"name":"Mersing","lat":2.4309,"lon":103.8361,"folder":"Mersing/ERA5"},
    {"name":"Ninh Thuan","lat":11.6900,"lon":109.1750,"folder":"NinhThuan/ERA5"},
]
STAMPS = ["2022121900","2022122000","2022122100","2022122200","2022122300",
          "2022122400","2022122500","2022122600","2024010100","2024020100",
          "2024030100","2024050100","2024060100","2024070100","2024080100",
          "2024090100","2024122000"]


def run_site(site, districts, centroids, population, selected):
    dashboard._MULTI_SOURCE_RISK.clear(); dashboard._MULTI_CACHE.pop("last",None)
    result=dashboard.run_multi_dispersion(site["lat"],site["lon"],site["name"],"Malaysia",
        STAMPS[0],STAMPS[-1],every_h=24,run_hours=120,source="ERA5",max_runs=1000,
        import_data=True,import_folders=[site["folder"]],selected_start_stamps=STAMPS,
        min_import_file_kb=10000.0,relate_weather=False,risk_weight_frequency=.4,
        risk_weight_dose=.1,risk_weight_population=.4)
    if not result.get("ok"): raise RuntimeError(f"{site['name']}: {result.get('error')}")
    records=(dashboard._MULTI_CACHE.get("last") or {}).get("event_district_records") or []
    hits,dose,_,_=robust.event_arrays(records,len(districts),"T")
    risk=np.zeros(len(districts),float)
    for row in result.get("vuln") or []:
        di=int(row["di"])
        if 0<=di<len(risk): risk[di]=float(row.get("source_risk") or 0.0)
    engine=revised.LayoutEngine(districts,centroids,population,records)
    baseline=engine.metric([],risk,hits); expanded=engine.metric(selected,risk,hits)
    grid_reach=sum(bool((r.get("threshold_metrics") or {}).get("T",{}).get("reached_receptor"))
                   for r in records)
    return {"site":site["name"],"matched_dates":len(STAMPS),"valid_archived_files":len(records),
        "receptor_grid_reaches":grid_reach,"district_attributable_reaches":baseline["n_reaching"],
        "baseline12_detected":baseline["n_detected_reaching"],
        "expanded20_detected":expanded["n_detected_reaching"],
        "baseline12_J1":baseline["J1"],"expanded20_J1":expanded["J1"],
        "baseline12_J2_conditional":baseline["J2"],"expanded20_J2_conditional":expanded["J2"],
        "baseline12_J3":baseline["J3"],"expanded20_J3":expanded["J3"],
        "baseline12_J":baseline["J"],"expanded20_J":expanded["J"],
        "delta_J1":expanded["J1"]-baseline["J1"],"delta_J2":expanded["J2"]-baseline["J2"],
        "delta_J":expanded["J"]-baseline["J"]}


def main():
    _,districts,centroids,population,_=robust.load_inputs()
    final=pd.read_csv(OUT/"Table_4_7_3i_Final_consensus_ERMS_revised_J2.csv")
    selected=final.district_index.astype(int).tolist()
    rows=[]
    for i,site in enumerate(SITES,1):
        print(f"[hypothetical validation {i}/{len(SITES)}] {site['name']}",flush=True)
        rows.append(run_site(site,districts,centroids,population,selected))
    pd.DataFrame(rows).to_csv(OUT/"Table_4_7_4_Hypothetical_validation_revised_J2.csv",
                              index=False,encoding="utf-8-sig")
    frame=pd.DataFrame(rows); x=np.arange(len(frame)); width=.34
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.3),constrained_layout=True)
    for ax,metric,title in zip(axes,("J1","J2_conditional","J"),
                               ("Risk-weighted coverage","Conditional event detection","Combined objective")):
        left=frame[f"baseline12_{metric}"]; right=frame[f"expanded20_{metric}"]
        ax.bar(x-width/2,left,width,label="Existing 12",color="#8A9198")
        ax.bar(x+width/2,right,width,label="Revised 12 + 8",color="#2A6F97")
        ax.set_xticks(x,frame.site);ax.set_ylim(0,1.05);ax.set_ylabel(metric.replace("_conditional",""))
        ax.set_title(title);ax.grid(axis="y",alpha=.18)
    axes[0].legend(frameon=False)
    fig.suptitle("Source-location holdout under revised conditional J2",fontweight="bold")
    fig.savefig(OUT/"Academic_Figures"/"Figure_4_7_4_Hypothetical_validation_revised_J2.png",
                dpi=320,bbox_inches="tight",facecolor="white")
    fig.savefig(OUT/"Academic_Figures"/"Figure_4_7_4_Hypothetical_validation_revised_J2.pdf",
                bbox_inches="tight",facecolor="white")
    plt.close(fig)
    (OUT/"Chapter_4_7_4_revised_J2_manifest.json").write_text(json.dumps({
        "hysplit_rerun":False,"layout":"12 existing plus revised eight-site consensus",
        "J2_denominator":"district-attributable Malaysia-reaching incidents",
        "matched_dates":STAMPS,"results":rows},indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2),flush=True)


if __name__=="__main__":main()
