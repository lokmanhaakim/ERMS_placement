"""Re-evaluate Chapter 4.7 with conditional ERMS event detection (revised J2).

This is an archive-only analysis.  It does not execute HYSPLIT and does not
modify the dashboard.  The compact event--district index created by
``runChapter47Era5Risk.py`` is reused.

Primary definition
------------------
For threshold-qualified incident e and station i,

    d_ei = 1 when station i is within R_c of at least one affected district.

Only incidents with at least one threshold-qualified Malaysian district enter
the denominator.  Individual and network detection are therefore

    J2_i = sum_e d_ei / N_reach
    J2(L) = sum_e max_(i in L) d_ei / N_reach.

The second expression is a union, so one incident is counted once even when
several stations detect it.  Receptor-grid reaches without a district mapping
are reported as a conservative lower-bound audit and are not used to optimise
a district-centroid station layout.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
import shapefile
from scipy.stats import spearmanr

import weatherDashboardApp as dashboard
import runChapter45To47Robustness as robust


ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "Chapter_4_7_ERA5_Risk_Results" / "event_district_robustness_index.json.gz"
OUT = ROOT / "Chapter_4_7_Revised_J2_Results"
FIG = OUT / "Academic_Figures"
DIST_SHP = ROOT / "hysplit4" / "working" / "gadm41_MYS_shp" / "gadm41_MYS_2.shp"
N_PLANNED = 6576
THRESHOLDS = ("0.1T", "T", "10T")
RADII = (50.0, 75.0, 100.0, 150.0)
WEIGHT_SETS = (
    ("Balanced", .45, .45, .10),
    ("Risk-priority", .65, .25, .10),
    ("Detection-priority", .25, .65, .10),
)
NPP_ORDER = ("Changjiang", "Fuqing", "LingAo", "Fangchenggang", "Kudankulam", "Madras")
SEASONS = ("NEM", "IM1", "SWM", "IM2")
COLORS = {"blue": "#2A6F97", "red": "#A23B45", "green": "#3F7D5B",
          "orange": "#C47C2E", "purple": "#745296", "grey": "#8A9198",
          "dark": "#24333D"}


def write_csv(name, value):
    frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    return frame


def season_for(value):
    d = pd.Timestamp(value); md = (d.month, d.day)
    if md >= (11, 10) or md <= (3, 26): return "NEM"
    if md <= (5, 14): return "IM1"
    if md <= (9, 24): return "SWM"
    return "IM2"


def minmax(values, eligible):
    values = np.asarray(values, float); out = np.zeros_like(values)
    part = values[eligible]
    if not len(part): return out
    lo, hi = float(part.min()), float(part.max())
    if hi > lo: out[eligible] = (part - lo) / (hi - lo)
    elif hi > 0: out[eligible] = 1.0
    return out


def risk_components(hits, dose, population, sample=None):
    sh = hits if sample is None else hits[sample]
    sd = dose if sample is None else dose[sample]
    frequency = sh.sum(axis=0) / float(N_PLANNED)
    maximum_dose = sd.max(axis=0) if len(sd) else np.zeros(hits.shape[1])
    eligible = frequency > 0
    fn = minmax(frequency, eligible)
    dn = minmax(maximum_dose, eligible)
    pn = minmax(population, eligible)
    primary = np.where(eligible, .4 * fn + .1 * dn + .4 * pn, 0.0)
    # Sensitivity model: frequency is deliberately omitted from J1.  The 1:4
    # dose:population weighting is preserved; scaling cancels in captured-risk J1.
    consequence = np.where(eligible, .1 * dn + .4 * pn, 0.0)
    return primary, consequence, frequency, maximum_dose, fn, dn, pn, eligible


class LayoutEngine:
    def __init__(self, districts, centroids, population, records):
        self.districts = districts
        self.centroids = np.asarray(centroids, float)
        self.population = np.asarray(population, float)
        self.records = records
        self.existing = dashboard.load_erms()
        self.existing_points = np.asarray([(float(x["lat"]), float(x["lon"]))
                                           for x in self.existing], float)
        self.existing_names = [str(x.get("name") or "") for x in self.existing]
        self.candidate_dist = dashboard._haversine_distance_matrix(self.centroids, self.centroids)
        self.existing_candidate_dist = dashboard._haversine_distance_matrix(
            self.existing_points, self.centroids)
        self.existing_dist = dashboard._haversine_distance_matrix(
            self.existing_points, self.existing_points)
        self.cover = {r: self.candidate_dist <= r for r in RADII}
        self.existing_cover = {r: np.any(self.existing_candidate_dist <= r, axis=0)
                               for r in RADII}

    def event_detection_matrix(self, hits, radius):
        return ((self.cover[radius].astype(np.uint16) @ hits.T.astype(np.uint16)) > 0)

    def existing_survival(self, d_min=100.0):
        survival = 1.0
        for a in range(len(self.existing)):
            for b in range(a + 1, len(self.existing)):
                if dashboard._erms_pair_is_excluded(self.existing_names[a], self.existing_names[b]):
                    continue
                p = max(0.0, (d_min - self.existing_dist[a, b]) / d_min)
                survival *= 1.0 - p
        return survival

    def j3(self, selected, de_novo=False, d_min=100.0):
        points = ([tuple(x) for x in self.existing_points] if not de_novo else [])
        names = (list(self.existing_names) if not de_novo else [])
        points += [tuple(self.centroids[i]) for i in selected]
        names += [str(self.districts[i]["name"]) for i in selected]
        if len(points) < 2: return 0.0
        dist = dashboard._haversine_distance_matrix(points, points)
        survival = 1.0
        for a in range(len(points)):
            for b in range(a + 1, len(points)):
                if dashboard._erms_pair_is_excluded(names[a], names[b]): continue
                survival *= 1.0 - max(0.0, (d_min - dist[a, b]) / d_min)
        return 1.0 - survival

    def metric(self, selected, risk, hits, radius=100.0, alpha=.5, beta=.4,
               gamma=.1, include_j3=True, de_novo=False):
        covered = np.zeros(len(self.districts), bool) if de_novo else self.existing_cover[radius].copy()
        if selected: covered |= np.any(self.cover[radius][np.asarray(selected, int)], axis=0)
        j1 = float(risk[covered].sum() / risk.sum()) if risk.sum() else 0.0
        reaching = hits.any(axis=1)
        detected = (np.any(hits[:, covered], axis=1) if covered.any()
                    else np.zeros(len(hits), bool))
        n_reach = int(reaching.sum())
        j2 = float(detected[reaching].mean()) if n_reach else np.nan
        j3 = self.j3(selected, de_novo=de_novo) if include_j3 and gamma else 0.0
        objective = alpha * j1 + beta * j2 - gamma * j3 if np.isfinite(j2) else np.nan
        return {"J": objective, "J1": j1, "J2": j2, "J3": j3,
                "covered": covered, "detected": detected, "reaching": reaching,
                "n_reaching": n_reach, "n_detected_reaching": int((detected & reaching).sum())}

    def optimize(self, risk, hits, eligible, radius=100.0, n_new=8,
                 alpha=.5, beta=.4, gamma=.1, include_j3=True, de_novo=False,
                 mode="objective", precomputed_detect=None):
        cover = self.cover[radius]
        cand_detect = (precomputed_detect if precomputed_detect is not None
                       else self.event_detection_matrix(hits, radius))
        reaching = hits.any(axis=1); n_reach = int(reaching.sum())
        covered = np.zeros(len(self.districts), bool) if de_novo else self.existing_cover[radius].copy()
        detected = (np.any(hits[:, covered], axis=1) if covered.any()
                    else np.zeros(len(hits), bool))
        risk_sum = float(risk.sum()) or 1.0
        selected = []; trace = []
        start = self.metric([], risk, hits, radius, alpha, beta, gamma, include_j3, de_novo)
        trace.append({"n_new": 0, **{k: start[k] for k in ("J", "J1", "J2", "J3")}})
        for step in range(int(n_new)):
            available = np.asarray(eligible, bool).copy()
            if selected:
                available[selected] = False
                available[np.min(self.candidate_dist[:, selected], axis=1) < 100.0] = False
            gains1 = cover.astype(float) @ (risk * ~covered) / risk_sum
            current_j1 = float(risk[covered].sum() / risk_sum)
            undetected_reach = reaching & ~detected
            gains2 = (cand_detect[:, undetected_reach].sum(axis=1) / n_reach
                      if n_reach else np.zeros(len(self.districts)))
            current_j2 = float(detected[reaching].mean()) if n_reach else 0.0
            scores = np.full(len(self.districts), -np.inf)
            if mode == "population":
                scores[available] = self.population[available]
            elif mode == "risk":
                scores[available] = current_j1 + gains1[available]
            else:
                candidate_indices = np.flatnonzero(available)
                for ci in candidate_indices:
                    trial_j3 = self.j3(selected + [int(ci)], de_novo=de_novo) if include_j3 and gamma else 0.0
                    scores[ci] = (alpha * (current_j1 + gains1[ci]) +
                                  beta * (current_j2 + gains2[ci]) - gamma * trial_j3)
            best = int(np.argmax(scores))
            if not np.isfinite(scores[best]): break
            selected.append(best)
            covered |= cover[best]
            detected |= cand_detect[best]
            metric = self.metric(selected, risk, hits, radius, alpha, beta, gamma,
                                 include_j3, de_novo)
            trace.append({"n_new": step + 1, **{k: metric[k] for k in ("J", "J1", "J2", "J3")},
                          "added": self.districts[best]["name"]})
        return selected, self.metric(selected, risk, hits, radius, alpha, beta, gamma,
                                     include_j3, de_novo), trace


def station_audit(engine, risk_primary, risk_consequence, hits, records, radius=100.0):
    station_cover = engine.existing_candidate_dist <= radius
    station_detect = ((station_cover.astype(np.uint16) @ hits.T.astype(np.uint16)) > 0)
    reaching = hits.any(axis=1); n_reach = int(reaching.sum())
    grid_reach = np.asarray([bool((x.get("threshold_metrics") or {}).get("T", {}).get(
        "reached_receptor")) for x in records])
    network = np.any(station_detect, axis=0)
    rows = []
    risk_sum = float(risk_primary.sum()) or 1.0
    consequence_sum = float(risk_consequence.sum()) or 1.0
    for i, station in enumerate(engine.existing):
        without = np.any(np.delete(station_detect, i, axis=0), axis=0)
        unique = station_detect[i] & ~without & reaching
        detected = station_detect[i] & reaching
        rows.append({
            "station": station["name"], "lat": station["lat"], "lon": station["lon"],
            "coverage_radius_km": radius, "districts_within_radius": int(station_cover[i].sum()),
            "N_reach_district_attributable": n_reach,
            "detected_reaching_incidents": int(detected.sum()),
            "J2_i_conditional": float(detected.sum() / n_reach),
            "unique_incidents_detected": int(unique.sum()),
            "unique_detection_fraction": float(unique.sum() / n_reach),
            "leave_one_out_delta_J2": float(network[reaching].mean() - without[reaching].mean()),
            "standalone_J1_primary": float(risk_primary[station_cover[i]].sum() / risk_sum),
            "standalone_J1_consequence_only": float(
                risk_consequence[station_cover[i]].sum() / consequence_sum),
            "weighted_standalone_0.5J1_0.4J2": float(
                .5 * risk_primary[station_cover[i]].sum() / risk_sum + .4 * detected.sum() / n_reach),
            "J2_conservative_lower_bound_all_receptor_grid_reaches": float(
                (station_detect[i] & grid_reach).sum() / grid_reach.sum()),
        })
    network_rows = [{
        "layout": "Existing 12 ERMS", "N_archive_events": len(records),
        "N_receptor_grid_reaches": int(grid_reach.sum()),
        "N_district_attributable_reaches": n_reach,
        "N_unmapped_receptor_grid_reaches": int((grid_reach & ~reaching).sum()),
        "detected_district_attributable_reaches": int((network & reaching).sum()),
        "J2_conditional_primary": float(network[reaching].mean()),
        "J2_conservative_lower_bound": float((network & grid_reach).sum() / grid_reach.sum()),
        "denominator_policy": "district-attributable threshold-qualified Malaysian incidents",
    }]
    group_rows = []
    dates = pd.to_datetime([x["start_utc"] for x in records])
    npps = np.asarray([x["npp"] for x in records]); seasons = np.asarray([season_for(x) for x in dates])
    for i, station in enumerate(engine.existing):
        for group_type, values, order in (("NPP", npps, NPP_ORDER), ("season", seasons, SEASONS)):
            for group in order:
                mask = reaching & (values == group); den = int(mask.sum())
                group_rows.append({"station": station["name"], "group_type": group_type,
                                   "group": group, "N_reach": den,
                                   "N_detected": int((station_detect[i] & mask).sum()),
                                   "J2_i_conditional": (float(station_detect[i, mask].mean())
                                                        if den else np.nan)})
    for group_type, values, order in (("NPP", npps, NPP_ORDER), ("season", seasons, SEASONS)):
        for group in order:
            mask = reaching & (values == group); den = int(mask.sum())
            group_rows.append({"station": "Existing network union", "group_type": group_type,
                               "group": group, "N_reach": den,
                               "N_detected": int((network & mask).sum()),
                               "J2_i_conditional": (float(network[mask].mean()) if den else np.nan)})
    return write_csv("Table_4_7_2_Existing_ERMS_revised_J2.csv", rows), write_csv(
        "Table_4_7_2a_J2_denominator_audit.csv", network_rows), write_csv(
        "Table_4_7_2b_Existing_ERMS_J2_by_NPP_and_season.csv", group_rows)


def optimize_and_robustness(engine, records, population, rng, bootstrap_b=1000):
    hits, dose, _, _ = robust.event_arrays(records, len(engine.districts), "T")
    (risk, consequence, frequency, maximum_dose, fn, dn, pn,
     eligible) = risk_components(hits, dose, population)
    district_rows = []
    for i, district in enumerate(engine.districts):
        district_rows.append({"district_index": i, "district": district["name"],
                              "state": district["state"], "lat": engine.centroids[i, 0],
                              "lon": engine.centroids[i, 1], "frequency": frequency[i],
                              "maximum_dose_msv": maximum_dose[i], "population": population[i],
                              "frequency_normalised": fn[i], "dose_normalised": dn[i],
                              "population_normalised": pn[i], "J1_risk_primary": risk[i],
                              "J1_risk_consequence_only": consequence[i], "eligible": eligible[i]})
    district_frame = write_csv("Table_4_7_1_District_risk_revised_J2_analysis.csv", district_rows)
    station_frame, denominator_audit, station_groups = station_audit(
        engine, risk, consequence, hits, records)

    # Full-sample primary and consequence-only objective-greedy layouts.
    detect100 = engine.event_detection_matrix(hits, 100.0)
    primary_sel, primary_metric, primary_trace = engine.optimize(
        risk, hits, eligible, precomputed_detect=detect100)
    consequence_sel, consequence_metric, consequence_trace = engine.optimize(
        consequence, hits, eligible, precomputed_detect=detect100)
    write_csv("Table_4_7_3_Objective_gain_vs_number_of_ERMS.csv",
              [{**x, "J1_model": "primary"} for x in primary_trace] +
              [{**x, "J1_model": "consequence_only"} for x in consequence_trace])

    # Individual candidate J1--J2 association diagnoses possible duplication.
    candidate_rows = []
    reaching = hits.any(axis=1); n_reach = int(reaching.sum())
    for i, district in enumerate(engine.districts):
        cov = engine.cover[100.0][i]
        candidate_rows.append({"district_index": i, "district": district["name"],
                               "J1_primary_standalone": float(risk[cov].sum()/risk.sum()),
                               "J1_consequence_standalone": float(consequence[cov].sum()/consequence.sum()),
                               "J2_conditional_standalone": float(detect100[i, reaching].mean())})
    candidates = write_csv("Table_4_7_J1_J2_nonredundancy_audit.csv", candidate_rows)
    correlation_rows = []
    for col in ("J1_primary_standalone", "J1_consequence_standalone"):
        rho, p = spearmanr(candidates[col], candidates.J2_conditional_standalone)
        correlation_rows.append({"comparison": f"{col} vs J2_conditional_standalone",
                                 "spearman_rho": rho, "p_value": p,
                                 "n_candidates": len(candidates)})
    correlation = write_csv("Table_4_7_J1_J2_redundancy_correlation.csv", correlation_rows)

    # Event bootstrap of the primary revised objective.
    selected_counts = np.zeros(len(engine.districts), int); boot_rows = []
    for b in range(bootstrap_b):
        sample = rng.integers(0, len(records), len(records))
        srisk, _, _, _, _, _, _, seligible = risk_components(hits, dose, population, sample)
        selected, metric, _ = engine.optimize(srisk, hits[sample], seligible,
                                               precomputed_detect=detect100[:, sample])
        selected_counts[selected] += 1
        boot_rows.append({"replicate": b+1, **{k: metric[k] for k in ("J", "J1", "J2", "J3")},
                          "N_reach_resampled": metric["n_reaching"],
                          "selected": "; ".join(engine.districts[i]["name"] for i in selected)})
        if (b+1) % 100 == 0: print(f"[revised J2 bootstrap {b+1}/{bootstrap_b}]", flush=True)
    boot = write_csv("Table_4_7_3a_Bootstrap_objective_replicates.csv", boot_rows)
    stability = write_csv("Table_4_7_3b_Bootstrap_station_stability.csv", [{
        "district_index": i, "district": engine.districts[i]["name"],
        "state": engine.districts[i]["state"], "lat": engine.centroids[i,0],
        "lon": engine.centroids[i,1], "selection_count": int(selected_counts[i]),
        "bootstrap_replicates": bootstrap_b,
        "selection_probability": selected_counts[i]/bootstrap_b,
        "robust_core_at_0.70": selected_counts[i]/bootstrap_b >= .70}
        for i in range(len(engine.districts))])
    boot_summary = write_csv("Table_4_7_3c_Bootstrap_objective_summary.csv", [{
        "component": col, "median": boot[col].median(), "ci95_low": boot[col].quantile(.025),
        "ci95_high": boot[col].quantile(.975), "bootstrap_replicates": bootstrap_b}
        for col in ("J", "J1", "J2", "J3")])

    # Weight--radius--threshold robustness using the revised conditional J2.
    config_rows=[]; site_rows=[]; layouts=[]
    for threshold in THRESHOLDS:
        th_hits, th_dose, _, _ = robust.event_arrays(records, len(engine.districts), threshold)
        th_risk, _, _, _, _, _, _, th_eligible = risk_components(th_hits, th_dose, population)
        for radius in RADII:
            td = engine.event_detection_matrix(th_hits, radius)
            for name, ra, rb, rg in WEIGHT_SETS:
                for use_j3 in (False, True):
                    gamma = rg if use_j3 else 0.0; total=ra+rb+gamma
                    alpha,beta,gamma=ra/total,rb/total,gamma/total
                    selected, metric, _ = engine.optimize(th_risk, th_hits, th_eligible,
                        radius=radius, alpha=alpha, beta=beta, gamma=gamma,
                        include_j3=use_j3, precomputed_detect=td)
                    key=f"{threshold}|{radius:g}|{name}|J3={int(use_j3)}"
                    layouts.append((key,set(selected)))
                    # Conditional event bootstrap: resample only the reaching incidents.
                    det = metric["detected"][metric["reaching"]].astype(float)
                    jb=[]
                    for _ in range(500):
                        sampled = det[rng.integers(0,len(det),len(det))] if len(det) else np.asarray([])
                        j2b=float(sampled.mean()) if len(sampled) else np.nan
                        jb.append(alpha*metric["J1"]+beta*j2b-gamma*metric["J3"])
                    config_rows.append({"configuration":key,"threshold":threshold,
                        "coverage_radius_km":radius,"weight_set":name,"include_J3":use_j3,
                        "alpha":alpha,"beta":beta,"gamma":gamma,"N_reach":metric["n_reaching"],
                        **{k:metric[k] for k in ("J","J1","J2","J3")},
                        "objective_bootstrap_median":float(np.nanmedian(jb)),
                        "objective_ci95_low":float(np.nanquantile(jb,.025)),
                        "objective_ci95_high":float(np.nanquantile(jb,.975)),
                        "selected":"; ".join(engine.districts[i]["name"] for i in selected)})
                    for rank,di in enumerate(selected,1):
                        site_rows.append({"configuration":key,"district_index":di,
                                          "district":engine.districts[di]["name"],"rank":rank})
    configs=write_csv("Table_4_7_3d_Weight_radius_threshold_robustness.csv",config_rows)
    sites=write_csv("Table_4_7_3e_Configuration_selected_sites.csv",site_rows)
    site_summary=sites.groupby(["district_index","district"],as_index=False).agg(
        selected_count=("rank","size"),median_rank=("rank","median"))
    site_summary["n_configurations"]=len(layouts)
    site_summary["selection_probability"]=site_summary.selected_count/len(layouts)
    write_csv("Table_4_7_3f_Selection_probability_across_configurations.csv",site_summary)
    jacc=[]
    for p,(na,la) in enumerate(layouts):
        for nb,lb in layouts[p+1:]:
            union=la|lb; jacc.append({"configuration_a":na,"configuration_b":nb,
                "Jaccard":len(la&lb)/len(union) if union else 1.0})
    jaccard=write_csv("Table_4_7_3g_Layout_pairwise_Jaccard.csv",jacc)
    # Final consensus combines stability to event resampling with stability to
    # the 72 weight--radius--threshold configurations.  A site is therefore not
    # discarded merely because it is absent from one family of configurations.
    # Selection remains sequential and suppresses candidates within 100 km of
    # every already-finalised region.
    bootstrap_lookup=stability.set_index("district_index").selection_probability.to_dict()
    consensus_candidates=site_summary.copy()
    consensus_candidates["bootstrap_selection_probability"]=(
        consensus_candidates.district_index.map(bootstrap_lookup).fillna(0.0))
    consensus_candidates["combined_consensus_score"]=(
        .5*consensus_candidates.selection_probability+
        .5*consensus_candidates.bootstrap_selection_probability)
    write_csv("Table_4_7_3f2_Combined_consensus_scores.csv",consensus_candidates)
    consensus=[]
    for row in consensus_candidates.sort_values(
            ["combined_consensus_score","selection_probability","median_rank"],
            ascending=[False,False,True]).itertuples():
        di=int(row.district_index)
        if consensus and np.min(engine.candidate_dist[di,consensus])<100: continue
        consensus.append(di)
        if len(consensus)==8: break

    # Baseline methods and simulated annealing, all scored with conditional J2.
    baseline=[]
    def add(method, selected, metric, model="primary"):
        baseline.append({"method":method,"J1_model":model,"n_new":len(selected),
            **{k:metric[k] for k in ("J","J1","J2","J3")},
            "N_reach":metric["n_reaching"],"detected_reaching":metric["n_detected_reaching"],
            "selected":"; ".join(engine.districts[i]["name"] for i in selected)})
    add("Existing ERMS only",[],engine.metric([],risk,hits))
    random_metrics=[]; eligible_idx=np.flatnonzero(eligible)
    for _ in range(250):
        chosen=[]
        for ci in rng.permutation(eligible_idx):
            if not chosen or np.min(engine.candidate_dist[ci,chosen])>=100: chosen.append(int(ci))
            if len(chosen)==8: break
        random_metrics.append(engine.metric(chosen,risk,hits))
    baseline.append({"method":"Random placement (median of 250)","J1_model":"primary",
        "n_new":8, **{k:float(np.median([m[k] for m in random_metrics])) for k in ("J","J1","J2","J3")},
        "N_reach":n_reach,"detected_reaching":np.nan,"selected":""})
    for method,mode in (("Population-only placement","population"),("Risk-only greedy","risk"),
                        ("Objective greedy","objective")):
        sel,met,_=engine.optimize(risk,hits,eligible,mode=mode,precomputed_detect=detect100)
        add(method,sel,met)
    dn_sel,dn_met,_=engine.optimize(risk,hits,eligible,n_new=20,de_novo=True,
                                     precomputed_detect=detect100)
    add("De novo (20 stations)",dn_sel,dn_met)
    current=list(primary_sel); current_metric=primary_metric; best=list(current); best_metric=current_metric
    for it in range(5000):
        temp=.05*(1e-3/.05)**(it/4999); proposal=list(current)
        pos=int(rng.integers(0,len(proposal))); replacement=int(rng.choice(eligible_idx))
        other=proposal[:pos]+proposal[pos+1:]
        if replacement in other or (other and np.min(engine.candidate_dist[replacement,other])<100): continue
        proposal[pos]=replacement; met=engine.metric(proposal,risk,hits)
        delta=met["J"]-current_metric["J"]
        if delta>=0 or rng.random()<math.exp(delta/max(temp,1e-12)):
            current,current_metric=proposal,met
            if met["J"]>best_metric["J"]: best,best_metric=list(proposal),met
    add("Simulated annealing",best,best_metric)
    add("Consensus robust layout",consensus,engine.metric(consensus,risk,hits))
    add("Objective greedy — consequence-only J1",consequence_sel,consequence_metric,"consequence_only")
    baselines=write_csv("Table_4_7_3h_Baseline_method_comparison_revised_J2.csv",baseline)

    final_rows=[]
    stable_lookup=stability.set_index("district_index").selection_probability.to_dict()
    config_lookup=site_summary.set_index("district_index").selection_probability.to_dict()
    consensus_lookup=consensus_candidates.set_index("district_index").combined_consensus_score.to_dict()
    for order,di in enumerate(consensus,1):
        final_rows.append({"order":order,"district_index":di,"district":engine.districts[di]["name"],
            "state":engine.districts[di]["state"],"lat":engine.centroids[di,0],"lon":engine.centroids[di,1],
            "bootstrap_selection_probability":stable_lookup.get(di,0.0),
            "configuration_selection_probability":config_lookup.get(di,0.0),
            "combined_consensus_score":consensus_lookup.get(di,0.0)})
    final=write_csv("Table_4_7_3i_Final_consensus_ERMS_revised_J2.csv",final_rows)

    # Out-of-sample leave-group-out evaluation.
    dates=pd.to_datetime([r["start_utc"] for r in records]); npps=np.asarray([r["npp"] for r in records])
    seasons=np.asarray([season_for(x) for x in dates]); oos=[]
    splits=[("train_2022_2023_test_2024",dates.year<=2023,dates.year==2024)]
    splits += [(f"leave_year_{y}_out",dates.year!=y,dates.year==y) for y in (2022,2023,2024)]
    splits += [(f"leave_NPP_{n}_out",npps!=n,npps==n) for n in NPP_ORDER]
    splits += [(f"leave_season_{s}_out",seasons!=s,seasons==s) for s in SEASONS]
    for label,train,test in splits:
        tri=np.flatnonzero(train);tei=np.flatnonzero(test)
        trisk,_,_,_,_,_,_,teligible=risk_components(hits,dose,population,tri)
        sel,trmet,_=engine.optimize(trisk,hits[tri],teligible,precomputed_detect=detect100[:,tri])
        terisk,_,_,_,_,_,_,_=risk_components(hits,dose,population,tei)
        temet=engine.metric(sel,terisk,hits[tei])
        oos.append({"holdout":label,"n_train_archive_events":len(tri),"n_test_archive_events":len(tei),
            "n_test_Malaysia_reaching":temet["n_reaching"],"n_test_detected":temet["n_detected_reaching"],
            "risk_weighted_coverage_J1":temet["J1"],"conditional_event_detection_J2":temet["J2"],
            "objective_train":trmet["J"],"objective_test":temet["J"],
            "objective_degradation":trmet["J"]-temet["J"],
            "selected":"; ".join(engine.districts[i]["name"] for i in sel)})
    oos_frame=write_csv("Table_4_7_3j_Out_of_sample_revised_J2.csv",oos)
    return {"districts":district_frame,"stations":station_frame,"denominator":denominator_audit,
            "groups":station_groups,"boot":boot,"boot_summary":boot_summary,"stability":stability,
            "configs":configs,"jaccard":jaccard,"baselines":baselines,"final":final,
            "oos":oos_frame,"correlation":correlation,"primary_trace":pd.DataFrame(primary_trace),
            "consequence_trace":pd.DataFrame(consequence_trace),"risk":risk,"consequence":consequence,
            "hits":hits,"primary_sel":primary_sel,"consequence_sel":consequence_sel,
            "consensus":consensus}


def academic_style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10.5,
        "axes.labelsize":9.5,"axes.spines.top":False,"axes.spines.right":False,
        "legend.frameon":False,"figure.dpi":150,"savefig.dpi":320})


def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/f"{name}.png",bbox_inches="tight",facecolor="white")
    fig.savefig(FIG/f"{name}.pdf",bbox_inches="tight",facecolor="white")
    plt.close(fig)


def make_figures(engine,result):
    academic_style()
    # District risk and revised final candidate regions.
    if DIST_SHP.exists():
        sf=shapefile.Reader(str(DIST_SHP),encoding="latin1")
        norm=Normalize(0,max(float(np.max(result["risk"])),1e-12));cmap=plt.get_cmap("YlOrRd")
        fig,ax=plt.subplots(figsize=(12,6.5),constrained_layout=True)
        for i,shape in enumerate(sf.shapes()):
            pts=np.asarray(shape.points);parts=list(shape.parts)+[len(pts)]
            for a,b in zip(parts[:-1],parts[1:]):
                ax.add_patch(MplPolygon(pts[a:b],closed=True,facecolor=cmap(norm(result["risk"][i])),
                                        edgecolor="white",linewidth=.25))
        for row in engine.existing: ax.scatter(row["lon"],row["lat"],marker="^",s=34,color=COLORS["dark"],zorder=5)
        for di in result["consensus"]:
            lat,lon=engine.centroids[di];latr=100/111;lonr=100/(111*max(math.cos(math.radians(lat)),.2))
            theta=np.linspace(0,2*np.pi,180)
            ax.fill(lon+lonr*np.cos(theta),lat+latr*np.sin(theta),color=COLORS["blue"],alpha=.10,zorder=2)
            ax.scatter(lon,lat,marker="*",s=80,color=COLORS["blue"],edgecolor="white",linewidth=.4,zorder=6)
        ax.autoscale_view();ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("Longitude (°E)");ax.set_ylabel("Latitude (°N)")
        ax.set_title("District risk and revised conditional-detection ERMS layout")
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,fraction=.028,pad=.02)
        cb.set_label("District risk index")
        ax.legend(handles=[Line2D([0],[0],marker="^",linestyle="",color=COLORS["dark"],label="Existing ERMS"),
                           Line2D([0],[0],marker="*",linestyle="",color=COLORS["blue"],markersize=10,label="Consensus candidate")],loc="lower left")
        save(fig,"Figure_4_7_1_District_risk_and_revised_ERMS")

    stations=result["stations"].sort_values("J2_i_conditional")
    fig,axes=plt.subplots(1,3,figsize=(15.5,6.2),constrained_layout=True)
    axes[0].barh(stations.station,stations.J2_i_conditional,color=COLORS["blue"])
    axes[0].set_xlabel(r"Conditional station sensitivity, $J_{2,i}$");axes[0].set_title("a  Standalone incident detection")
    axes[1].barh(stations.station,stations.leave_one_out_delta_J2,color=COLORS["orange"])
    axes[1].set_xlabel(r"Network loss after removal, $\Delta J_2$");axes[1].set_title("b  Marginal network importance")
    axes[2].scatter(stations.standalone_J1_primary,stations.J2_i_conditional,
                    s=35+300*stations.unique_detection_fraction,color=COLORS["purple"],alpha=.8)
    for row in stations.nlargest(4,"weighted_standalone_0.5J1_0.4J2").itertuples():
        axes[2].annotate(row.station,(row.standalone_J1_primary,row.J2_i_conditional),xytext=(4,4),textcoords="offset points",fontsize=8)
    axes[2].set_xlabel(r"Standalone risk coverage, $J_{1,i}$");axes[2].set_ylabel(r"Conditional detection, $J_{2,i}$")
    axes[2].set_title("c  Risk coverage versus detection")
    for ax in axes: ax.grid(alpha=.16)
    fig.suptitle("Performance of the existing 12-station ERMS network under revised J2",fontweight="bold")
    save(fig,"Figure_4_7_2_Existing_ERMS_revised_J2")

    baseline=result["baselines"];b=baseline[baseline.J1_model.eq("primary")].sort_values("J")
    top=result["stability"].nlargest(15,"selection_probability").sort_values("selection_probability")
    oos=result["oos"].sort_values("conditional_event_detection_J2")
    fig,axes=plt.subplots(1,3,figsize=(16,6.2),constrained_layout=True)
    axes[0].barh(b.method,b.J,color=np.where(b.method.str.contains("Existing|Random"),COLORS["grey"],COLORS["blue"]))
    axes[0].set_xlabel("Objective J");axes[0].set_title("a  Method comparison")
    axes[1].barh(top.district,top.selection_probability,color=np.where(top.selection_probability>=.7,COLORS["green"],COLORS["grey"]))
    axes[1].axvline(.7,color=COLORS["red"],ls="--",lw=1);axes[1].set_xlim(0,1)
    axes[1].set_xlabel("Bootstrap selection probability");axes[1].set_title("b  Placement stability")
    axes[2].barh(oos.holdout.str.replace("leave_","",regex=False).str.replace("_out","",regex=False),
                 oos.conditional_event_detection_J2,color=COLORS["green"])
    axes[2].set_xlim(0,1.03);axes[2].set_xlabel(r"Held-out conditional $J_2$");axes[2].set_title("c  Out-of-sample detection")
    for ax in axes: ax.grid(axis="x",alpha=.16)
    fig.suptitle("Revised ERMS optimisation robustness and generalisation",fontweight="bold")
    save(fig,"Figure_4_7_3_Optimisation_robustness_revised_J2")

    pt=pd.DataFrame(result["primary_trace"]);ct=pd.DataFrame(result["consequence_trace"])
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    axes[0].plot(pt.n_new,pt.J,marker="o",lw=2,color=COLORS["blue"],label="Primary J1")
    axes[0].plot(ct.n_new,ct.J,marker="s",lw=2,color=COLORS["orange"],label="Consequence-only J1")
    axes[0].set_xlabel("Number of additional ERMS stations");axes[0].set_ylabel("Objective J")
    axes[0].set_title("a  Sequential objective improvement");axes[0].legend()
    cand=pd.read_csv(OUT/"Table_4_7_J1_J2_nonredundancy_audit.csv")
    axes[1].scatter(cand.J1_primary_standalone,cand.J2_conditional_standalone,
                    s=18,color=COLORS["purple"],alpha=.65,label="Primary J1")
    axes[1].scatter(cand.J1_consequence_standalone,cand.J2_conditional_standalone,
                    s=18,color=COLORS["green"],alpha=.5,label="Consequence-only J1")
    axes[1].set_xlabel("Standalone J1");axes[1].set_ylabel("Standalone conditional J2")
    axes[1].set_title("b  Empirical J1–J2 association");axes[1].legend()
    for ax in axes: ax.grid(alpha=.16)
    save(fig,"Figure_4_7_3a_Objective_gain_and_J1_J2_audit")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=4702)
    parser.add_argument("--bootstrap",type=int,default=1000)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with gzip.open(INDEX,"rt",encoding="utf-8") as handle: records=json.load(handle)
    records_loaded,districts,centroids,population,zones=robust.load_inputs()
    if len(records_loaded)!=len(records): raise RuntimeError("Event-index load mismatch")
    engine=LayoutEngine(districts,centroids,population,records)
    result=optimize_and_robustness(engine,records,population,np.random.default_rng(args.seed),
                                   max(100,args.bootstrap))
    make_figures(engine,result)
    audit=result["denominator"].iloc[0]
    manifest={"analysis":"Chapter 4.7 revised conditional J2","new_hysplit_runs":0,
        "archive_events":len(records),"threshold":"T","planned_denominator_for_frequency":N_PLANNED,
        "J2_primary_denominator":"threshold-qualified district-attributable Malaysia-reaching incidents",
        "N_receptor_grid_reaches":int(audit.N_receptor_grid_reaches),
        "N_district_attributable_reaches":int(audit.N_district_attributable_reaches),
        "coverage_radius_primary_km":100.0,"additional_stations":8,
        "bootstrap_replicates":max(100,args.bootstrap),"random_seed":args.seed,
        "J1_primary":"0.4 frequency_norm + 0.1 max_dose_norm + 0.4 population_norm; frequency>0 eligibility",
        "J1_sensitivity":"0.1 max_dose_norm + 0.4 population_norm; frequency>0 eligibility",
        "J2":"union of detected Malaysia-reaching incidents / district-attributable Malaysia-reaching incidents",
        "output_directory":str(OUT)}
    (OUT/"analysis_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=="__main__": main()
