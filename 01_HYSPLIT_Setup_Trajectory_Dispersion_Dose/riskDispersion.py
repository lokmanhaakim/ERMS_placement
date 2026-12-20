# -*- coding: utf-8 -*-
"""
riskDispersion.py -- GoMetStat risk & dispersion engine.

Pure numeric/plotting helpers (no GRIB I/O; the app does extraction then
calls these). Three capabilities:
  1) rain_along_path      -> cumulative precipitation & wet-deposition proxy
  2) composite_scores     -> per-NPP relative risk ranking toward a receptor
  3) gaussian_plume_grid  -> simple constant-source Gaussian dispersion footprint
"""
import io, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except Exception:
    HAS_CARTOPY = False

R_EARTH = 6371.0
INK = "#152430"; TEAL = "#15667f"; NAVY = "#0f3b54"; AMBER = "#c78f34"; OK = "#2e9e5b"
ACADEMIC_COLORS = ["#1f5a78", "#a65f2b", "#3f7d5a", "#76558f",
                   "#4f6d8a", "#9b4d4d", "#68733d", "#b0783c"]


def _academic_axis(ax, panel=None, grid_axis="y"):
    """Publication-oriented axis styling shared by thesis figures."""
    ax.set_facecolor("white")
    ax.grid(True, axis=grid_axis, color="#d9dee2", linewidth=.55, alpha=.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#6d777d"); ax.spines["bottom"].set_color("#6d777d")
    ax.tick_params(labelsize=8, colors="#30383d")
    if panel:
        ax.text(-.065, 1.025, panel, transform=ax.transAxes, fontsize=10,
                fontweight="bold", color=INK, va="bottom")
    return ax

# status -> source-term weight (operational plants emit; shutdown ~ residual)
STATUS_FACTOR = {"operational": 1.0, "construction": 0.5, "shutdown": 0.10, "other": 0.20}


def _dispersion_map_axes(fig, extent, draw_labels=True):
    """Create the common geographic background for every spatial dispersion plot.

    The helper keeps ERA5/GDAS/NCEP, Gaussian, HYSPLIT and Eulerian figures on
    the same visual map layout.  When Cartopy is unavailable the plot still has
    the correct geographic extent, lon/lat axes and an ocean-coloured fallback.
    """
    lo0, lo1, la0, la1 = [float(v) for v in extent]
    if lo0 == lo1:
        lo0 -= 1.0; lo1 += 1.0
    if la0 == la1:
        la0 -= 1.0; la1 += 1.0
    if HAS_CARTOPY:
        ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
        ax.set_extent([lo0, lo1, la0, la1], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN, facecolor="#dceaf1", zorder=0)
        ax.add_feature(cfeature.LAND, facecolor="#edf1e8", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=.65, edgecolor="#617984", zorder=.5)
        ax.add_feature(cfeature.BORDERS, linewidth=.45, edgecolor="#8498a2", zorder=.5)
        gl = ax.gridlines(draw_labels=draw_labels, linewidth=.35, color="#9fb2bd",
                          alpha=.55, linestyle="--", zorder=.4)
        if draw_labels:
            gl.top_labels = False; gl.right_labels = False
            gl.xlabel_style = {"size": 7, "color": "#536872"}
            gl.ylabel_style = {"size": 7, "color": "#536872"}
        return ax, {"transform": ccrs.PlateCarree()}
    ax = fig.add_subplot(111)
    ax.set_facecolor("#dceaf1"); ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(True, color="#9fb2bd", lw=.35, alpha=.55, linestyle="--")
    return ax, {}


# --------------------------------------------------------------------------- geo
def haversine_km(lat1, lon1, lat2, lon2):
    p = math.pi / 180.0
    dphi = (lat2 - lat1) * p; dl = (lon2 - lon1) * p
    a = math.sin(dphi / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    p = math.pi / 180.0
    y = math.sin((lon2 - lon1) * p) * math.cos(lat2 * p)
    x = (math.cos(lat1 * p) * math.sin(lat2 * p)
         - math.sin(lat1 * p) * math.cos(lat2 * p) * math.cos((lon2 - lon1) * p))
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def plume_coverage_area_km2(lats, lons, values, dlat=None, dlon=None,
                            threshold_frac=1e-3):
    """Area of unique plume cells at or above a fraction of the peak.

    Cell area is evaluated on a sphere, so east-west width contracts with
    latitude. Grid spacing may be supplied for sparse HYSPLIT output or inferred
    from regular Gaussian/Eulerian coordinates.
    """
    la = np.asarray(lats, dtype=float).ravel()
    lo = np.asarray(lons, dtype=float).ravel()
    va = np.asarray(values, dtype=float).ravel()
    n = min(la.size, lo.size, va.size)
    empty = {"area_km2": 0.0, "n_cells": 0,
             "threshold_frac": float(threshold_frac),
             "threshold_value": 0.0, "peak_value": 0.0}
    if n == 0:
        return empty
    la, lo, va = la[:n], lo[:n], va[:n]
    good = np.isfinite(la) & np.isfinite(lo) & np.isfinite(va)
    if not np.any(good):
        return empty
    la, lo, va = la[good], lo[good], np.maximum(va[good], 0.0)
    peak = float(np.max(va)) if va.size else 0.0
    cutoff = peak * max(float(threshold_frac), 0.0)
    if peak <= 0:
        return empty

    def inferred_spacing(coords):
        u = np.unique(np.round(coords, 8))
        dif = np.diff(np.sort(u))
        dif = dif[dif > 1e-8]
        return float(np.min(dif)) if dif.size else 0.0

    dlat = abs(float(dlat)) if dlat is not None else inferred_spacing(la)
    dlon = abs(float(dlon)) if dlon is not None else inferred_spacing(lo)
    if dlat <= 0 or dlon <= 0:
        return {**empty, "threshold_value": cutoff, "peak_value": peak}

    cells = {}
    for y, x, v in zip(la, lo, va):
        key = (round(float(y), 7), round(float(x), 7))
        if v > cells.get(key, -1.0):
            cells[key] = float(v)
    selected_lats = [key[0] for key, value in cells.items()
                     if value > 0 and value >= cutoff]
    rad = math.pi / 180.0
    base = (R_EARTH ** 2) * (dlat * rad) * (dlon * rad)
    area = sum(base * max(math.cos(y * rad), 0.0) for y in selected_lats)
    return {"area_km2": float(area), "n_cells": len(selected_lats),
            "threshold_frac": float(threshold_frac), "threshold_value": cutoff,
            "peak_value": peak, "dlat": dlat, "dlon": dlon}


def ang_diff(a, b):
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return d


# ------------------------------------------------------------------ wind toward
def toward_frequency(wdir, wspd, bearing, tol_deg=45.0, calm=0.5):
    """Fraction of time the *transport* direction (wdir+180) lies within tol of
    the source->receptor bearing. wdir is meteorological (direction FROM)."""
    wdir = np.asarray(wdir, float); wspd = np.asarray(wspd, float)
    m = np.isfinite(wdir) & np.isfinite(wspd) & (wspd >= calm)
    if not m.any():
        return 0.0, 0.0, 0
    transport = (wdir[m] + 180.0) % 360.0
    diff = np.abs((transport - bearing + 180.0) % 360.0 - 180.0)
    hit = diff <= tol_deg
    return float(hit.mean()), float(np.nanmean(wspd[m])), int(m.sum())


# --------------------------------------------------------- rain along trajectory
def rain_along_path(times, lats, lons, rain_mm, scav_coeff=0.02):
    """Cumulative precipitation encountered along a trajectory path and a simple
    wet-deposition proxy WD = 1 - exp(-k * sum(rain)).
    rain_mm : per-step precipitation (mm) sampled at each path point."""
    rain = np.asarray(rain_mm, float); rain = np.where(np.isfinite(rain), rain, 0.0)
    cum = np.cumsum(rain)
    total = float(cum[-1]) if len(cum) else 0.0
    wet_dep = 1.0 - math.exp(-scav_coeff * total)
    return {"cum": cum.tolist(), "total_mm": round(total, 2),
            "wet_dep_frac": round(wet_dep, 4), "n": int(len(rain))}


def plot_rain_along_path(times, rain_mm, cum, label="Trajectory"):
    rain = np.asarray(rain_mm, float); cum = np.asarray(cum, float)
    x = np.arange(len(rain))
    fig, ax1 = plt.subplots(figsize=(9.6, 3.6), dpi=110)
    ax1.bar(x, rain, color=TEAL, alpha=0.8, width=0.9, label="Precip / step (mm)")
    ax1.set_ylabel("Precip per step (mm)", color=TEAL, fontsize=9)
    ax1.tick_params(axis="y", labelcolor=TEAL, labelsize=8)
    ax1.set_xlabel("Step along back-trajectory (0 = receptor)", fontsize=9)
    ax2 = ax1.twinx()
    ax2.plot(x, cum, color=AMBER, lw=2.2, label="Cumulative (mm)")
    ax2.set_ylabel("Cumulative precip (mm)", color=AMBER, fontsize=9)
    ax2.tick_params(axis="y", labelcolor=AMBER, labelsize=8)
    ax1.set_title(f"Precipitation along {label} (wet-scavenging exposure)",
                  fontsize=11, fontweight="bold", color=INK)
    n = len(x)
    if n > 12:
        step = max(1, n // 12)
        ax1.set_xticks(x[::step])
        ax1.set_xticklabels([times[i] for i in x[::step]], rotation=45,
                            ha="right", fontsize=6.5)
    else:
        ax1.set_xticks(x); ax1.set_xticklabels(times, rotation=45, ha="right", fontsize=6.5)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white"); plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------- composite scoring
def _norm(vals):
    v = np.asarray(vals, float)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return np.zeros_like(v)
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-12:
        return np.where(np.isfinite(v), 1.0, 0.0)
    out = (v - lo) / (hi - lo)
    return np.where(np.isfinite(out), out, 0.0)


def composite_scores(items, weights=None):
    """items: list of dicts each with keys:
        name,country,status,lat,lon,dist_km,mw,freq,rain_mm
    Returns items augmented with normalized sub-scores + total, ranked desc.
    Risk ~ freq (directional) x proximity(1/dist) x source(mw*statusfactor) x rain."""
    w = {"dir": 1.0, "prox": 1.0, "src": 1.0, "rain": 0.7}
    if weights:
        w.update(weights)
    prox = [1.0 / max(d["dist_km"], 1.0) for d in items]
    src = [max(d["mw"], 0.0) * STATUS_FACTOR.get(d["status"], 0.2) for d in items]
    rain = [max(d.get("rain_mm", 0.0), 0.0) for d in items]
    freq = [max(d["freq"], 0.0) for d in items]
    n_dir = _norm(freq); n_prox = _norm(prox); n_src = _norm(src); n_rain = _norm(rain)
    for i, d in enumerate(items):
        # multiplicative core (direction & proximity are gating), rain as additive uplift
        core = (w["dir"] * n_dir[i]) * (w["prox"] * n_prox[i] + 0.05) \
               * (w["src"] * n_src[i] + 0.05)
        score = core * (1.0 + w["rain"] * n_rain[i])
        d["s_dir"] = round(float(n_dir[i]), 3)
        d["s_prox"] = round(float(n_prox[i]), 3)
        d["s_src"] = round(float(n_src[i]), 3)
        d["s_rain"] = round(float(n_rain[i]), 3)
        d["score_raw"] = float(score)
    mx = max((d["score_raw"] for d in items), default=1.0) or 1.0
    for d in items:
        d["score"] = round(100.0 * d["score_raw"] / mx, 1)
    items.sort(key=lambda d: -d["score"])
    for i, d in enumerate(items):
        d["rank"] = i + 1
    return items


def trajectory_risk_scores(items):
    """Trajectory-based risk. items need: name,country,status,lat,lon,dist_km,mw,
    reach_frac (fraction of generated trajectories that ENTER the receptor country),
    near_frac, align_frac, n_traj. Score = reach_frac x proximity x source-term."""
    prox = [1.0 / max(d["dist_km"], 1.0) for d in items]
    src = [max(d.get("mw", 0.0), 0.0) * STATUS_FACTOR.get(d.get("status"), 0.2) for d in items]
    n_prox = _norm(prox); n_src = _norm(src)
    for i, d in enumerate(items):
        core = max(d.get("reach_frac", 0.0), 0.0) * (n_prox[i] + 0.05) * (n_src[i] + 0.05)
        d["s_prox"] = round(float(n_prox[i]), 3)
        d["s_src"] = round(float(n_src[i]), 3)
        d["score_raw"] = float(core)
    mx = max((d["score_raw"] for d in items), default=1.0) or 1.0
    for d in items:
        d["score"] = round(100.0 * d["score_raw"] / mx, 1)
    items.sort(key=lambda d: (-d["score"], -d.get("reach_frac", 0.0)))
    for i, d in enumerate(items):
        d["rank"] = i + 1
    return items


def traj_risk_to_csv(ranked):
    cols = ["rank", "name", "country", "status", "lat", "lon", "dist_km", "mw",
            "n_traj", "reach_frac", "near_frac", "align_frac", "s_prox", "s_src", "score"]
    lines = [",".join(cols)]
    for d in ranked:
        lines.append(",".join(str(d.get(c, "")) for c in cols))
    return "\n".join(lines)


def plot_risk_ranking(ranked, topn=15, receptor="Malaysia"):
    top = ranked[:topn][::-1]
    names = [f"{d['name']} ({d['country']})" for d in top]
    scores = [d["score"] for d in top]
    cols = [OK if d["status"] == "operational" else (AMBER if d["status"] == "construction"
            else "#7d909b") for d in top]
    fig, ax = plt.subplots(figsize=(9.8, max(3.2, 0.42 * len(top) + 1)), dpi=110)
    ax.barh(range(len(top)), scores, color=cols, edgecolor="#24343d", linewidth=0.4)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Relative risk score (100 = highest)", fontsize=9)
    ax.set_title(f"NPP transport-risk ranking toward {receptor}",
                 fontsize=12, fontweight="bold", color=INK)
    for i, s in enumerate(scores):
        ax.text(s + 1, i, f"{s:.0f}", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, 108)
    ax.grid(axis="x", color="#e6eef2", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white"); plt.close(fig)
    return buf.getvalue()


def risk_to_csv(ranked):
    cols = ["rank", "name", "country", "status", "lat", "lon", "dist_km", "mw",
            "freq", "rain_mm", "s_dir", "s_prox", "s_src", "s_rain", "score"]
    lines = [",".join(cols)]
    for d in ranked:
        lines.append(",".join(str(d.get(c, "")) for c in cols))
    return "\n".join(lines)


# ------------------------------------------------------------------- dispersion
def gaussian_plume_grid(src_lat, src_lon, u_ms, v_ms, Q=1.0, half_life_h=192.0,
                        span_deg=35.0, n=201, spread_deg=20.0, sig_min_km=8.0,
                        H_mix=1000.0, max_hours=360.0):
    """Constant-source Gaussian plume, vertically integrated (column) concentration.
    Wind (u,v) constant (mean over period). Plume centreline follows the mean wind;
    lateral spread sigma_y = sigma_a * x_km**sigma_p ; radioactive decay exp(-lambda t).
    Returns (LON, LAT, C) with C in arbitrary units (Q sets absolute scale)."""
    spd = math.hypot(u_ms, v_ms)
    lons = np.linspace(src_lon - span_deg, src_lon + span_deg, n)
    lats = np.linspace(src_lat - span_deg, src_lat + span_deg, n)
    LON, LAT = np.meshgrid(lons, lats)
    C = np.zeros_like(LON)
    if spd < 0.1:
        return LON, LAT, C  # calm -> no coherent plume
    # unit vectors: along-wind (transport) and cross-wind
    ax_e, ax_n = u_ms / spd, v_ms / spd            # east, north components (m/s dir)
    # local km per degree
    kx = 111.32 * math.cos(src_lat * math.pi / 180.0)
    ky = 110.57
    dxs = (LON - src_lon) * kx      # km east
    dys = (LAT - src_lat) * ky      # km north
    x = dxs * ax_e + dys * ax_n     # downwind distance (km)
    y = -dxs * ax_n + dys * ax_e    # crosswind distance (km)
    lam = math.log(2.0) / (half_life_h * 3600.0)
    spd_kmh = spd * 3.6
    tan_s = math.tan(math.radians(max(1.0, min(spread_deg, 70.0))))
    downwind = x > 0
    xx = np.where(downwind, x, np.nan)
    sig_y = np.maximum(sig_min_km, xx * tan_s)     # km, angular fan
    t_s = (xx / max(spd_kmh, 0.1)) * 3600.0
    within = downwind & (t_s <= max_hours * 3600.0)
    with np.errstate(over="ignore", invalid="ignore"):
        conc = (Q / (math.sqrt(2 * math.pi) * (sig_y * 1000.0) * H_mix * (spd))) \
               * np.exp(-0.5 * (y / sig_y) ** 2) * np.exp(-lam * t_s)
    C = np.where(within & np.isfinite(conc), conc, 0.0)
    return LON, LAT, C


def _hotspot_sigmas(x_m, stability="D", terrain="standard",
                     sample_time_min=10.0, surface_roughness_cm=3.0):
    """Briggs sigma-y/z curves used by the HotSpot screening formulation."""
    x = np.maximum(np.asarray(x_m, float), 10.0)
    cls = str(stability or "D").upper().strip()[:1]
    if cls not in "ABCDEF":
        cls = "D"
    city = str(terrain or "standard").lower().startswith(("city", "urban"))
    if city:
        if cls in "AB":
            sy = 0.32 * x / np.sqrt(1.0 + 0.0004 * x)
            sz = 0.24 * x * np.sqrt(1.0 + 0.0010 * x)
        elif cls == "C":
            sy = 0.22 * x / np.sqrt(1.0 + 0.0004 * x)
            sz = 0.20 * x
        elif cls == "D":
            sy = 0.16 * x / np.sqrt(1.0 + 0.0004 * x)
            sz = 0.14 * x / np.sqrt(1.0 + 0.0003 * x)
        else:
            sy = 0.11 * x / np.sqrt(1.0 + 0.0004 * x)
            sz = 0.08 * x / np.sqrt(1.0 + 0.0015 * x)
    else:
        coeff = {
            "A": (0.22, 0.0001, 0.20, 0.0, 0.0),
            "B": (0.16, 0.0001, 0.12, 0.0, 0.0),
            "C": (0.11, 0.0001, 0.080, 0.0002, -0.5),
            "D": (0.08, 0.0001, 0.060, 0.0015, -0.5),
            "E": (0.06, 0.0001, 0.030, 0.0003, -1.0),
            "F": (0.04, 0.0001, 0.016, 0.0003, -1.0),
        }[cls]
        ay, by, az, bz, pz = coeff
        sy = ay * x / np.sqrt(1.0 + by * x)
        sz = az * x * (1.0 + bz * x) ** pz if bz else az * x
        z0 = min(max(float(surface_roughness_cm), 3.0), 300.0)
        sz *= (z0 / 3.0) ** 0.2
    sy *= (max(float(sample_time_min), 1.0 / 60.0) / 10.0) ** 0.2
    return np.maximum(sy, 0.1), np.maximum(sz, 0.1)


def hotspot_gaussian_grid(src_lat, src_lon, u_ms, v_ms,
                          material_at_risk_bq=1.0e12, damage_ratio=1.0,
                          leakpath_factor=1.0, airborne_fraction=1.0,
                          respirable_fraction=1.0, release_duration_min=10.0,
                          effective_height_m=20.0, receptor_height_m=1.5,
                          wind_reference_height_m=10.0, wind_profile_exponent=0.2,
                          stability="D", terrain="standard",
                          surface_roughness_cm=3.0, sample_time_min=10.0,
                          deposition_velocity_ms=0.003,
                          washout_coefficient_s=0.0, half_life_h=192.0,
                          inversion_height_m=0.0, span_deg=8.0, n=301,
                          max_distance_km=200.0):
    """Configurable HotSpot-style Gaussian screening footprint.

    This open implementation follows the documented Gaussian assumptions but
    is not the proprietary HotSpot executable or a regulatory dose model.
    Output is mean respirable air activity concentration in Bq/m3.
    """
    spd_ref = math.hypot(float(u_ms), float(v_ms))
    n = int(min(max(int(n), 51), 801))
    span_deg = min(max(float(span_deg), 0.1), 90.0)
    lons = np.linspace(src_lon - span_deg, src_lon + span_deg, n)
    lats = np.linspace(src_lat - span_deg, src_lat + span_deg, n)
    LON, LAT = np.meshgrid(lons, lats)
    C = np.zeros_like(LON)
    if spd_ref < 0.1:
        return LON, LAT, C, {"error": "Wind speed below 0.1 m/s"}

    H = max(float(effective_height_m), 0.0)
    z = min(max(float(receptor_height_m), 0.0), 200.0)
    zref = min(max(float(wind_reference_height_m), 2.0), 100.0)
    p = min(max(float(wind_profile_exponent), 0.0), 1.0)
    wind_h = max(H, 2.0)
    spd = max(spd_ref * (wind_h / zref) ** p, 0.1)
    ax_e, ax_n = float(u_ms) / spd_ref, float(v_ms) / spd_ref
    kx = 111.32 * math.cos(src_lat * math.pi / 180.0)
    ky = 110.57
    dx_m = (LON - src_lon) * kx * 1000.0
    dy_m = (LAT - src_lat) * ky * 1000.0
    x = dx_m * ax_e + dy_m * ax_n
    y = -dx_m * ax_n + dy_m * ax_e
    max_x = min(max(float(max_distance_km), 0.01), 10000.0) * 1000.0
    downwind = (x >= 10.0) & (x <= max_x)
    xx = np.where(downwind, x, 10.0)
    sy, sz = _hotspot_sigmas(xx, stability, terrain, sample_time_min,
                              surface_roughness_cm)

    total_bq = max(float(material_at_risk_bq), 0.0)
    total_bq *= min(max(float(damage_ratio), 0.0), 1.0)
    total_bq *= min(max(float(leakpath_factor), 0.0), 1.0)
    total_bq *= min(max(float(airborne_fraction), 0.0), 1.0)
    total_bq *= min(max(float(respirable_fraction), 0.0), 1.0)
    release_s = max(float(release_duration_min) * 60.0, 1.0)
    q_rate = total_bq / release_s

    vertical = (np.exp(-0.5 * ((z - H) / sz) ** 2)
                + np.exp(-0.5 * ((z + H) / sz) ** 2)) / sz
    L = max(float(inversion_height_m), 0.0)
    if L > 0:
        mixed = np.full_like(vertical, math.sqrt(2.0 * math.pi) / L)
        blend = np.clip((sz - 0.7 * L) / max(0.3 * L, 1e-9), 0.0, 1.0)
        vertical = (1.0 - blend) * vertical + blend * mixed

    vd = max(float(deposition_velocity_ms), 0.0)
    if vd > 0:
        xi = np.geomspace(10.0, max(max_x, 10.1), 900)
        _, szi = _hotspot_sigmas(xi, stability, terrain, sample_time_min,
                                  surface_roughness_cm)
        gi = (math.sqrt(2.0 / math.pi) / (spd * szi)
              * np.exp(-0.5 * (H / szi) ** 2))
        integ = np.zeros_like(xi)
        integ[1:] = np.cumsum(0.5 * (gi[1:] + gi[:-1]) * np.diff(xi))
        depletion = np.exp(-vd * np.interp(xx, xi, integ))
    else:
        depletion = np.ones_like(xx)

    travel_s = xx / spd
    decay_lambda = (math.log(2.0) / (float(half_life_h) * 3600.0)
                    if float(half_life_h) > 0 else 0.0)
    washout = max(float(washout_coefficient_s), 0.0)
    removal = np.exp(-(decay_lambda + washout) * travel_s) * depletion
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        conc = (q_rate / (2.0 * math.pi * spd * sy)
                * np.exp(-0.5 * (y / sy) ** 2) * vertical * removal)
    C = np.where(downwind & np.isfinite(conc), np.maximum(conc, 0.0), 0.0)
    meta = {
        "model": "HotSpot-style Gaussian screening",
        "source_term_bq": total_bq, "release_rate_bq_s": q_rate,
        "wind_reference_speed_ms": spd_ref, "wind_at_release_height_ms": spd,
        "stability_class": str(stability).upper(), "terrain": str(terrain),
        "max_distance_km": max_x / 1000.0, "grid_n": n,
    }
    return LON, LAT, C, meta


def plot_dispersion(LON, LAT, C, src, target, src_name="NPP", target_name="Malaysia",
                    conc_at_target=None, reaches=False, u_ms=0.0, v_ms=0.0):
    fig = plt.figure(figsize=(10.6, 6.4), dpi=110)
    ax, tf = _dispersion_map_axes(
        fig, [LON.min(), LON.max(), LAT.min(), LAT.max()])
    Cmax = float(np.nanmax(C)) if np.isfinite(C).any() else 0.0
    if Cmax > 0:
        Cn = C / Cmax
        lv = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
        cf = ax.contourf(LON, LAT, np.clip(Cn, 1e-6, 1.0), levels=lv,
                         cmap="turbo", alpha=0.72, extend="max", **tf)
        cb = fig.colorbar(cf, ax=ax, shrink=0.75, pad=0.02)
        cb.set_label("Relative column concentration (of max)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    ax.scatter([src[1]], [src[0]], s=150, marker="*", c=AMBER, edgecolors="white",
               linewidths=0.8, zorder=6, label=src_name, **tf)
    ax.scatter([target[1]], [target[0]], s=130, marker="^", c=NAVY, edgecolors="white",
               linewidths=0.8, zorder=6, label=target_name, **tf)
    # mean-wind arrow
    spd = math.hypot(u_ms, v_ms)
    if spd > 0.1:
        sc = 6.0 / spd
        ax.annotate("", xy=(src[1] + u_ms * sc * 0.15, src[0] + v_ms * sc * 0.15),
                    xytext=(src[1], src[0]),
                    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.6), zorder=7,
                    **({"xycoords": ccrs.PlateCarree()._as_mpl_transform(ax)} if HAS_CARTOPY else {}))
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9, facecolor="white")
    sub = f"mean wind {spd:.1f} m/s"
    if conc_at_target is not None and Cmax > 0:
        sub += f"  |  receptor conc = {100.0*conc_at_target/Cmax:.2g}% of max"
    sub += "  |  " + ("PLUME REACHES RECEPTOR" if reaches else "plume misses receptor")
    ax.set_title(f"Gaussian dispersion footprint: {src_name} -> {target_name}\n{sub}",
                 fontsize=11, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white"); plt.close(fig)
    return buf.getvalue()


def sample_grid(LON, LAT, C, lat, lon):
    j = int(np.abs(LAT[:, 0] - lat).argmin())
    i = int(np.abs(LON[0, :] - lon).argmin())
    return float(C[j, i])


def plot_conc_contour(lats, lons, conc, src, target, src_name="NPP",
                      target_name="Malaysia", title=None,
                      unit_label="Relative concentration (of max)"):
    """Filled-contour of a HYSPLIT concentration field (scattered grid points
    from con2asc). conc are summed column concentrations per point."""
    lats = np.asarray(lats, float); lons = np.asarray(lons, float)
    conc = np.asarray(conc, float)
    m = np.isfinite(conc) & (conc > 0)
    fig = plt.figure(figsize=(10.6, 6.4), dpi=110)
    pad = 3.0
    if m.any():
        extent = [min(float(lons[m].min()), src[1], target[1]) - pad,
                  max(float(lons[m].max()), src[1], target[1]) + pad,
                  min(float(lats[m].min()), src[0], target[0]) - pad,
                  max(float(lats[m].max()), src[0], target[0]) + pad]
    else:
        extent = [min(src[1], target[1]) - pad, max(src[1], target[1]) + pad,
                  min(src[0], target[0]) - pad, max(src[0], target[0]) + pad]
    ax, tf = _dispersion_map_axes(fig, extent)
    if m.sum() >= 3:
        cmax = float(conc[m].max())
        cn = conc[m] / cmax
        lv = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
        try:
            cf = ax.tricontourf(lons[m], lats[m], np.clip(cn, 1e-6, 1.0),
                                levels=lv, cmap="turbo", alpha=0.75, extend="max", **tf)
            cb = fig.colorbar(cf, ax=ax, shrink=0.75, pad=0.02)
            cb.set_label(unit_label, fontsize=8)
            cb.ax.tick_params(labelsize=7)
        except Exception:
            ax.scatter(lons[m], lats[m], c=cn, cmap="turbo", s=8, **tf)
    else:
        ax.text(0.5, 0.5, "No non-zero concentration in ASCII output",
                transform=ax.transAxes, ha="center", color=INK)
    ax.scatter([src[1]], [src[0]], s=150, marker="*", c=AMBER, edgecolors="white",
               linewidths=0.8, zorder=6, label=src_name, **tf)
    ax.scatter([target[1]], [target[0]], s=130, marker="^", c=NAVY, edgecolors="white",
               linewidths=0.8, zorder=6, label=target_name, **tf)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9, facecolor="white")
    ax.set_title(title or f"HYSPLIT dispersion (hycs_std): {src_name} -> {target_name}",
                 fontsize=11, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white"); plt.close(fig)
    return buf.getvalue()


def conc_reaches(lats, lons, conc, target, radius_deg=1.5, frac=1e-3):
    """Does the concentration field have meaningful values near the target?"""
    lats = np.asarray(lats, float); lons = np.asarray(lons, float); conc = np.asarray(conc, float)
    m = np.isfinite(conc) & (conc > 0)
    if not m.any():
        return False, 0.0
    cmax = float(conc[m].max())
    near = m & (np.abs(lats - target[0]) <= radius_deg) & (np.abs(lons - target[1]) <= radius_deg)
    if not near.any():
        return False, 0.0
    ratio = float(conc[near].max() / cmax)
    return ratio >= frac, ratio


# ------- quartile dose scatter (con2asc frames), MATLAB-style green->red -------
DOSE_CMAP = [(0.00, 0.70, 0.00), (0.60, 0.85, 0.00),
             (1.00, 0.70, 0.00), (1.00, 0.10, 0.10)]  # green, yellow-green, orange, red
# Edit this one tuple to change every cumulative-effective-dose map legend.
CUMULATIVE_DOSE_LEGEND_MSV = (1e-5, 1e-4, 1e-3, 1e-1)


def _geo_ring(lat0, lon0, radius_km, n=181):
    """Points on a circle of given great-circle radius around (lat0,lon0)."""
    R = R_EARTH
    d = radius_km / R
    lat1 = math.radians(lat0); lon1 = math.radians(lon0)
    brg = np.radians(np.linspace(0, 360, n))
    lat2 = np.arcsin(np.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * math.sin(d) * math.cos(lat1),
                             math.cos(d) - math.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 540) % 360 - 180


def plot_dose_frame(lat, lon, vals, src, target, field="", time_label="",
                    src_name="NPP", target_name="Malaysia",
                    alpha=0.28, point_size=30, extent=None, unit="conc",
                    title=None, fixed_log_ticks=None):
    """Square scatter of a single time-step field, coloured by *quartile category*
    (green/yellow-green/orange/red) of the non-zero values at that time. Low marker
    alpha lets dense clusters accumulate into stronger colour."""
    from matplotlib.colors import ListedColormap, BoundaryNorm
    lat = np.asarray(lat, float); lon = np.asarray(lon, float); vals = np.asarray(vals, float)
    m = np.isfinite(vals) & (vals > 0)
    # square, equal-area-ish extent centred on the data
    if extent:
        lo0, lo1, la0, la1 = extent
    elif m.any():
        pad = 2.5
        lo0, lo1 = lon[m].min() - pad, lon[m].max() + pad
        la0, la1 = lat[m].min() - pad, lat[m].max() + pad
    else:
        lo0, lo1, la0, la1 = src[1] - 18, src[1] + 18, src[0] - 18, src[0] + 18
    cx = (lo0 + lo1) / 2.0; cy = (la0 + la1) / 2.0
    half = max(lo1 - lo0, la1 - la0) / 2.0
    lo0, lo1, la0, la1 = cx - half, cx + half, cy - half, cy + half  # square window
    fig = plt.figure(figsize=(7.2, 7.2), dpi=115)
    ax, tf = _dispersion_map_axes(fig, [lo0, lo1, la0, la1])
    if not HAS_CARTOPY:
        ax.set_aspect("equal", adjustable="box")
    # quartile categories
    if m.any() and fixed_log_ticks is not None:
        from matplotlib.colors import LogNorm
        ticks = np.asarray(fixed_log_ticks, float)
        ticks = ticks[np.isfinite(ticks) & (ticks > 0)]
        ticks = np.unique(np.sort(ticks))
        if ticks.size < 2:
            raise ValueError("fixed_log_ticks requires at least two positive values")
        v = vals[m]
        oi = np.argsort(v)                # strongest drawn last (on top)
        cmap = ListedColormap(DOSE_CMAP)
        norm = LogNorm(vmin=float(ticks[0]), vmax=float(ticks[-1]), clip=True)
        ax.scatter(lon[m][oi], lat[m][oi], c=np.clip(v[oi], ticks[0], ticks[-1]),
                   cmap=cmap, norm=norm, s=point_size, alpha=alpha,
                   linewidths=0, **tf)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, ticks=ticks.tolist(), shrink=0.6,
                          pad=0.02, aspect=28)
        cb.ax.set_yticklabels([f"{tick:.0e}" if tick < 1 else f"{tick:g}"
                               for tick in ticks], fontsize=7)
        cb.set_label(f"{field or 'value'} ({unit})", fontsize=8)
    elif m.sum() >= 4:
        v = vals[m]
        q = np.quantile(v, [0.25, 0.50, 0.75])
        cat = np.ones(v.shape)
        cat[v > q[0]] = 2; cat[v > q[1]] = 3; cat[v > q[2]] = 4
        oi = np.argsort(v)                # strongest drawn last (on top)
        cmap = ListedColormap(DOSE_CMAP)
        norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
        ax.scatter(lon[m][oi], lat[m][oi], c=cat[oi], cmap=cmap, norm=norm,
                   s=point_size, alpha=alpha, linewidths=0, **tf)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, ticks=[1, 2, 3, 4], shrink=0.6, pad=0.02, aspect=28)
        cb.ax.set_yticklabels([f"≤{q[0]:.1e}", f"≤{q[1]:.1e}",
                               f"≤{q[2]:.1e}", f">{q[2]:.1e}"], fontsize=7)
        cb.set_label(f"{field or 'value'} ({unit}) - quartile", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No non-zero values at this step", transform=ax.transAxes,
                ha="center", color=INK)
    ax.scatter([src[1]], [src[0]], s=95, marker="D", c="#101418", edgecolors="white",
               linewidths=0.7, zorder=7, label=src_name, **tf)
    ax.scatter([target[1]], [target[0]], s=115, marker="^", c=NAVY, edgecolors="white",
               linewidths=0.7, zorder=7, label=target_name, **tf)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9, facecolor="white")
    ax.set_title(title or f"{field}   |   {time_label}", fontsize=11,
                 fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white"); plt.close(fig)
    return buf.getvalue()

def plot_rain_elev(hours, elev, precip, label="Trajectory", unit_precip="mm"):
    """x = hour along trajectory, y(left) = elevation (line), background bars =
    precipitation. Matches the requested 4c style."""
    hours = np.asarray(hours, float); elev = np.asarray(elev, float)
    precip = np.asarray(precip, float); precip = np.where(np.isfinite(precip), precip, 0.0)
    fig, ax1 = plt.subplots(figsize=(9.8, 4.2), dpi=115)
    ax2 = ax1.twinx()
    # background precipitation bars (behind)
    w = (abs(hours[1] - hours[0]) * 0.85) if len(hours) > 1 else 1.0
    ax2.bar(hours, precip, width=w, color=TEAL, alpha=0.30, zorder=1,
            label="Precipitation")
    ax2.set_ylabel(f"Precipitation ({unit_precip})", color=TEAL, fontsize=9)
    ax2.tick_params(axis="y", labelcolor=TEAL, labelsize=8)
    if np.isfinite(precip).any() and precip.max() > 0:
        ax2.set_ylim(0, precip.max() * 1.25)
    # elevation line (front)
    ax1.plot(hours, elev, color=AMBER, lw=2.2, marker="o", markersize=3,
             zorder=3, label="Elevation")
    ax1.set_ylabel("Elevation (m AGL)", color="#a5701f", fontsize=9)
    ax1.tick_params(axis="y", labelcolor="#a5701f", labelsize=8)
    ax1.set_xlabel("Hour along trajectory (0 = release point)", fontsize=9)
    ax1.set_zorder(ax2.get_zorder() + 1); ax1.patch.set_visible(False)  # line above bars
    ax1.grid(True, axis="x", color="#e6eef2", lw=0.5)
    ax1.set_title(f"Rain & elevation along trajectory - {label}",
                  fontsize=11, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_profile(levels, columns):
    """Vertical sounding: wind speed & direction shear (left) and temperature /
    potential-temperature lapse (right) vs height, from profile.exe output."""
    def col(name):
        return np.array([lv.get(name, np.nan) for lv in levels], float)
    H = col("HGTS")
    if not np.isfinite(H).any():
        P = col("PRES") if "PRES" in columns else col("PRSS")
        H = P  # fall back to pressure as vertical coordinate
    u = col("UWND"); v = col("VWND"); T = col("TEMP"); rh = col("RELH")
    spd = np.sqrt(u**2 + v**2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 5.4), dpi=115, sharey=True)
    ax1.plot(spd, H, color=TEAL, lw=2, marker="o", ms=3)
    ax1.set_xlabel("Wind speed (m/s)", fontsize=9, color=TEAL)
    ax1.set_ylabel("Height (m AGL)" if "HGTS" in columns else "Pressure", fontsize=9)
    ax1.grid(True, color="#e6eef2", lw=0.5)
    ax1.set_title("Wind shear", fontsize=10, color=INK)
    if np.isfinite(T).any():
        ax2.plot(T, H, color=AMBER, lw=2, marker="o", ms=3, label="Temp T")
    TH = col("TPOT")
    if np.isfinite(TH).any():
        ax2.plot(TH, H, color=NAVY, lw=2, marker="s", ms=3, label="Pot. temp θ")
        ax2.legend(fontsize=7.5, loc="upper right")
    ax2.set_xlabel("Temperature (K)", fontsize=9, color="#a5701f")
    ax2.set_ylabel("Height (m AGL)" if "HGTS" in columns else "Pressure", fontsize=9)
    ax2.tick_params(labelleft=True, labelsize=8)
    ax2.grid(True, color="#e6eef2", lw=0.5)
    ax2.set_title("T & θ lapse (stability)", fontsize=10, color=INK)
    fig.suptitle("Vertical profile at the source (profile.exe)", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_stability_stairs(time_labels, series, title="Stability comparison over time"):
    """Stairs (step) plot comparing stability class (1=A very unstable .. 7=G very
    stable) from up to three methods over time. `series` = {name: [idx or None]}."""
    x = np.arange(len(time_labels) + 1)  # stairs edges
    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=115)
    colors = {"vmixing (Pasquill)": "#d23b3b",       # red
              "Bulk Richardson": "#2f64b5",          # blue
              "Environmental lapse rate": "#2e9e5b"} # green
    for name, vals in series.items():
        v = np.array([np.nan if x_ is None else x_ for x_ in vals], float)
        col = colors.get(name, "#666")
        ax.stairs(v, x, baseline=None, color=col, linewidth=2.2, label=name)
        ax.plot(np.arange(len(vals)) + 0.5, v, "o", color=col, ms=3.5)
    ax.set_ylim(0.5, 7.5)
    ax.set_yticks([1, 2, 3, 4, 5, 6, 7])
    ax.set_yticklabels(["A very unstable", "B unstable", "C sl. unstable",
                        "D neutral", "E sl. stable", "F stable", "G very stable"], fontsize=8)
    ax.invert_yaxis()  # unstable at top, stable at bottom
    n = len(time_labels)
    step = max(1, n // 12)
    ax.set_xticks(np.arange(n)[::step] + 0.5)
    ax.set_xticklabels([time_labels[i] for i in range(0, n, step)], rotation=45,
                       ha="right", fontsize=7)
    ax.grid(True, axis="y", color="#e6eef2", lw=0.6)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.set_title(title, fontsize=12, fontweight="bold", color=INK)
    ax.set_xlabel("Time", fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_dose_timeseries(days, series, source_name="NPP", limit_mSvh=5e-4):
    """Effective-dose-rate (mSv/h) time series for the top affected districts, with a
    0.5 µSv/h reference limit line — matches the requested figure."""
    days = np.asarray(days, float)
    fig, ax = plt.subplots(figsize=(10.6, 4.4), dpi=115)
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, (name, vals) in enumerate(series.items()):
        ax.plot(days, np.asarray(vals, float), lw=1.9, color=cols[i % 10], label=name)
    ax.axhline(limit_mSvh, ls="--", lw=1.6, color="#d23b3b")
    if len(days):
        ax.text(days.min(), limit_mSvh * 1.04, "0.5 µSv h⁻¹ equivalent",
                color="#d23b3b", fontsize=8.5, va="bottom", fontweight="bold")
    ax.set_xlabel("Number of days after release", fontsize=9)
    ax.set_ylabel("Effective dose (mSv/h)", fontsize=9)
    ax.set_title(f"Effective dose time series — top 5 affected districts\nSource: {source_name}",
                 fontsize=12, fontweight="bold", color=INK)
    ax.legend(fontsize=8, loc="upper right", framealpha=.9)
    ax.grid(True, color="#e6eef2", lw=0.6)
    ax.margins(x=0.01)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def particle_plume_coordinates(particles, src):
    """Project particle positions onto down-plume and cross-plume axes.

    The down-plume axis is estimated from the distance-weighted displacement of the
    particle cloud from the source. ``along_km`` is parallel to transport and
    ``cross_km`` is perpendicular to it (the horizontal axis of an X-section).
    """
    rows = []
    for p in particles or []:
        try:
            la, lo, hg = float(p["lat"]), float(p["lon"]), float(p["hgt"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(la) and np.isfinite(lo) and np.isfinite(hg):
            rows.append((la, lo, max(hg, 0.0)))
    if not rows:
        return None
    arr = np.asarray(rows, dtype=float)
    lat, lon, hgt = arr[:, 0], arr[:, 1], arr[:, 2]
    lat0, lon0 = float(src[0]), float(src[1])
    north = (lat - lat0) * 110.574
    east = (lon - lon0) * 111.320 * math.cos(math.radians(lat0))
    radius = np.hypot(east, north)

    # Give the transported edge of the cloud more influence than newly emitted
    # particles clustered at the source.
    weights = np.maximum(radius, 1.0)
    axis_e = float(np.average(east, weights=weights))
    axis_n = float(np.average(north, weights=weights))
    axis_len = math.hypot(axis_e, axis_n)
    if axis_len < 1e-9:
        j = int(np.argmax(radius))
        axis_e, axis_n = float(east[j]), float(north[j])
        axis_len = math.hypot(axis_e, axis_n)
    if axis_len < 1e-9:
        axis_e, axis_n, axis_len = 0.0, 1.0, 1.0
    unit_e, unit_n = axis_e / axis_len, axis_n / axis_len
    along = east * unit_e + north * unit_n
    cross = -east * unit_n + north * unit_e
    bearing = (math.degrees(math.atan2(unit_e, unit_n)) + 360.0) % 360.0
    return {"along_km": along, "cross_km": cross, "height_m": hgt,
            "bearing_deg": bearing, "n": int(len(hgt))}


def plot_particles_side(particles, src, source_name="NPP", coordinates=None):
    """Side elevation: particle height against distance along the plume axis."""
    pc = coordinates or particle_plume_coordinates(particles, src)
    if not pc:
        return None
    along = pc["along_km"]; cross = pc["cross_km"]; hgt = pc["height_m"]
    fig, ax = plt.subplots(figsize=(10.4, 5.2), dpi=115)
    sc = ax.scatter(along, hgt, c=cross, cmap="coolwarm", s=8, alpha=0.65,
                    linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("Cross-plume offset (km)", fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.scatter([0], [0], s=150, marker="*", c=AMBER, edgecolors="k", linewidths=0.7,
               zorder=5, label=source_name)
    ax.axhline(0, color="#596a73", lw=1.0)
    ax.axvline(0, color="#9fb2bd", lw=0.8, ls="--")
    ax.set_xlabel("Distance along plume axis (km)", fontsize=9)
    ax.set_ylabel("Particle height (m AGL)", fontsize=9)
    ax.set_title(f"HYSPLIT particle side view — plume bearing {pc['bearing_deg']:.0f}°\n"
                 f"{source_name} (n={pc['n']})", fontsize=11, fontweight="bold", color=INK)
    ax.grid(True, color="#e2eaee", lw=0.55); ax.legend(fontsize=8, loc="upper right")
    ax.margins(x=0.02, y=0.05)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_particles_xsect(particles, src, source_name="NPP", coordinates=None):
    """Vertical HYSPLIT-style X-section perpendicular to plume transport."""
    pc = coordinates or particle_plume_coordinates(particles, src)
    if not pc:
        return None
    along = pc["along_km"]; cross = pc["cross_km"]; hgt = pc["height_m"]
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=115)
    sc = ax.scatter(cross, hgt, c=along, cmap="viridis", s=8, alpha=0.68,
                    linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("Down-plume distance (km)", fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.scatter([0], [0], s=145, marker="*", c=AMBER, edgecolors="k", linewidths=0.7,
               zorder=5, label="plume centreline")
    ax.axhline(0, color="#596a73", lw=1.0)
    ax.axvline(0, color="#596a73", lw=0.9, ls="--", alpha=0.75)
    lim = float(np.nanmax(np.abs(cross))) if len(cross) else 1.0
    if np.isfinite(lim) and lim > 0:
        ax.set_xlim(-lim * 1.05, lim * 1.05)
    ax.set_xlabel("Cross-plume distance (km; perpendicular to transport)", fontsize=9)
    ax.set_ylabel("Particle height (m AGL)", fontsize=9)
    ax.set_title(f"HYSPLIT X-sect — looking along plume bearing {pc['bearing_deg']:.0f}°\n"
                 f"{source_name} (n={pc['n']})", fontsize=11, fontweight="bold", color=INK)
    ax.grid(True, color="#e2eaee", lw=0.55); ax.legend(fontsize=8, loc="upper right")
    ax.margins(y=0.05)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_particles_3d(particles, src, tgt, source_name="NPP", target_name="Malaysia"):
    """3-D view of the Lagrangian particle cloud (PARDUMP): x=lon, y=lat, z=height,
    coloured by altitude, with the source and receptor on the ground plane — shows
    how particles are released and lofted from the source."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d proj)
    if not particles:
        return None
    lon = np.array([p["lon"] for p in particles], float)
    lat = np.array([p["lat"] for p in particles], float)
    hgt = np.array([p["hgt"] for p in particles], float)
    fig = plt.figure(figsize=(10.4, 7.0), dpi=115)
    ax = fig.add_subplot(111, projection="3d")
    # ground-projected "map" shadow at z=0
    ax.scatter(lon, lat, np.zeros_like(hgt), s=4, c="#9fb2bd", alpha=0.12, zorder=1)
    sc = ax.scatter(lon, lat, hgt, c=hgt, cmap="turbo", s=7, alpha=0.7, zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.02); cb.set_label("Particle height (m AGL)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.scatter([src[1]], [src[0]], [0], s=160, marker="*", c=AMBER, edgecolors="k",
               linewidths=0.7, zorder=6, label=source_name)
    ax.scatter([tgt[1]], [tgt[0]], [0], s=110, marker="^", c=NAVY, edgecolors="white",
               linewidths=0.7, zorder=6, label=target_name)
    ax.set_xlabel("Longitude", fontsize=9, labelpad=8)
    ax.set_ylabel("Latitude", fontsize=9, labelpad=8)
    ax.set_zlabel("Height (m AGL)", fontsize=9, labelpad=6)
    ax.set_title(f"Lagrangian particle cloud from {source_name}  (n={len(particles)})",
                 fontsize=12, fontweight="bold", color=INK)
    ax.legend(fontsize=8, loc="upper left")
    ax.view_init(elev=22, azim=225)
    try:
        ax.set_box_aspect((1, 1, 0.5))
    except Exception:
        pass
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_particles_map(particles, src, tgt, source_name="NPP", target_name="Malaysia"):
    """2-D plan-view map of the Lagrangian particles (lon/lat) coloured by height —
    the geographic layout shown beneath the 3-D cloud."""
    if not particles:
        return None
    lon = np.array([p["lon"] for p in particles], float)
    lat = np.array([p["lat"] for p in particles], float)
    hgt = np.array([p["hgt"] for p in particles], float)
    fig = plt.figure(figsize=(10.4, 6.0), dpi=115)
    pad = 2.0
    ax, tf = _dispersion_map_axes(fig, [
        min(lon.min(), src[1], tgt[1]) - pad, max(lon.max(), src[1], tgt[1]) + pad,
        min(lat.min(), src[0], tgt[0]) - pad, max(lat.max(), src[0], tgt[0]) + pad])
    sc = ax.scatter(lon, lat, c=hgt, cmap="turbo", s=7, alpha=0.6, linewidths=0, **tf)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02); cb.set_label("Particle height (m AGL)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.scatter([src[1]], [src[0]], s=170, marker="*", c=AMBER, edgecolors="k", linewidths=0.7,
               zorder=6, label=source_name, **tf)
    ax.scatter([tgt[1]], [tgt[0]], s=120, marker="^", c=NAVY, edgecolors="white", linewidths=0.7,
               zorder=6, label=target_name, **tf)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"Particle positions — plan view ({source_name})", fontsize=12,
                 fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def particles_to_kmz(particles, out_path, source_name="NPP", src=None, max_pts=20000):
    """Write the particle cloud as a KMZ (zipped KML) with per-particle points at
    their altitude, coloured by height — openable in Google Earth."""
    import zipfile
    if not particles:
        return None
    pts = particles[:max_pts]
    hs = [p["hgt"] for p in pts]
    hmin, hmax = (min(hs), max(hs)) if hs else (0.0, 1.0)

    def _bin(h):
        if hmax - hmin < 1e-6:
            return 0
        return min(4, int((h - hmin) / (hmax - hmin) * 5))
    # KML colours are aabbggrr (alpha,blue,green,red)
    palette = ["ff00a000", "ff00d0d0", "ff0090ff", "ff2020ff", "ff2000a0"]
    styles = "".join(
        f'<Style id="h{i}"><IconStyle><scale>0.35</scale><color>{palette[i]}</color>'
        f'<Icon><href>http://maps.google.com/mapfiles/kml/shapes/donut.png</href></Icon>'
        f'</IconStyle></Style>' for i in range(5))
    body = []
    if src:
        body.append(f'<Placemark><name>{source_name}</name><styleUrl>#src</styleUrl>'
                    f'<Point><altitudeMode>relativeToGround</altitudeMode>'
                    f'<coordinates>{src[1]:.5f},{src[0]:.5f},0</coordinates></Point></Placemark>')
    for p in pts:
        body.append(f'<Placemark><styleUrl>#h{_bin(p["hgt"])}</styleUrl><Point>'
                    f'<altitudeMode>relativeToGround</altitudeMode>'
                    f'<coordinates>{p["lon"]:.5f},{p["lat"]:.5f},{max(p["hgt"],0):.1f}'
                    f'</coordinates></Point></Placemark>')
    kml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           f'<name>Lagrangian particles - {source_name}</name>'
           '<Style id="src"><IconStyle><scale>1.2</scale><color>ff4ea9e0</color>'
           '<Icon><href>http://maps.google.com/mapfiles/kml/shapes/star.png</href></Icon>'
           '</IconStyle></Style>' + styles + "".join(body) + '</Document></kml>')
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", kml)
    return out_path

def plot_frequency_map(lats, lons, freq, src, tgt, source_name="NPP", target_name="Malaysia",
                       sources=None):
    """Map of how OFTEN the plume covered each cell across the dispersion ensemble
    (frequency 0..1) — coloured by frequency, with source and receptor."""
    lats = np.asarray(lats, float); lons = np.asarray(lons, float); freq = np.asarray(freq, float)
    fig = plt.figure(figsize=(10.6, 6.4), dpi=115)
    pad = 3.0
    if len(lats):
        extent = [min(float(lons.min()), src[1], tgt[1]) - pad,
                  max(float(lons.max()), src[1], tgt[1]) + pad,
                  min(float(lats.min()), src[0], tgt[0]) - pad,
                  max(float(lats.max()), src[0], tgt[0]) + pad]
    else:
        extent = [min(src[1], tgt[1]) - pad, max(src[1], tgt[1]) + pad,
                  min(src[0], tgt[0]) - pad, max(src[0], tgt[0]) + pad]
    ax, tf = _dispersion_map_axes(fig, extent)
    if len(lats):
        order = np.argsort(freq)
        sc = ax.scatter(lons[order], lats[order], c=freq[order], cmap="turbo", s=16,
                        vmin=0, vmax=1, alpha=0.85, linewidths=0, **tf)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label("Plume frequency (fraction of runs covering the cell)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    source_rows = list(sources or [])
    if source_rows:
        for j, row in enumerate(source_rows):
            ax.scatter([row["lon"]], [row["lat"]], s=175, marker="*",
                       color=plt.cm.tab10(j % 10), edgecolors="k", linewidths=.7,
                       zorder=6, label=row.get("name", f"NPP {j + 1}"), **tf)
    else:
        ax.scatter([src[1]], [src[0]], s=160, marker="*", c=AMBER, edgecolors="k", linewidths=0.7,
                   zorder=6, label=source_name, **tf)
    ax.scatter([tgt[1]], [tgt[0]], s=120, marker="^", c=NAVY, edgecolors="white", linewidths=0.7,
               zorder=6, label=target_name, **tf)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"Plume-reach frequency map — {source_name} ({len(lats)} cells)",
                 fontsize=12, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_ensemble_confidence_map(cell_counts, n_sources, src, tgt,
                                 source_name="NPP", target_name="Malaysia"):
    """Spatial agreement map for meteorological dispersion footprints.

    ``cell_counts`` maps each (lat, lon) cell to the number of successful
    ERA5/GDAS/NCEP footprints containing it. Colours therefore represent exact
    ensemble support (1/N ... N/N), not a calibrated probabilistic confidence.
    """
    if not cell_counts or int(n_sources) < 1:
        return None
    from matplotlib.colors import ListedColormap, BoundaryNorm
    keys = list(cell_counts)
    lats = np.asarray([key[0] for key in keys], float)
    lons = np.asarray([key[1] for key in keys], float)
    counts = np.asarray([cell_counts[key] for key in keys], int)
    n_sources = int(n_sources); pad = 3.0
    extent = [min(float(lons.min()), src[1], tgt[1]) - pad,
              max(float(lons.max()), src[1], tgt[1]) + pad,
              min(float(lats.min()), src[0], tgt[0]) - pad,
              max(float(lats.max()), src[0], tgt[0]) + pad]
    fig = plt.figure(figsize=(10.8, 6.6), dpi=115)
    ax, tf = _dispersion_map_axes(fig, extent)
    colours = ["#fdae61", "#41b6c4", "#08589e", "#54278f"][:n_sources]
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(np.arange(.5, n_sources + 1.5, 1.0), cmap.N)
    order = np.argsort(counts)
    sc = ax.scatter(lons[order], lats[order], c=counts[order], cmap=cmap, norm=norm,
                    marker="s", s=20, alpha=.82, linewidths=0, zorder=4, **tf)
    cb = fig.colorbar(sc, ax=ax, ticks=np.arange(1, n_sources + 1),
                      shrink=.78, pad=.025)
    cb.ax.set_yticklabels([f"{i}/{n_sources} dataset(s)" for i in range(1, n_sources + 1)])
    cb.set_label("Exact meteorological-dataset agreement", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.scatter([src[1]], [src[0]], s=165, marker="*", c=AMBER,
               edgecolors="black", linewidths=.8, zorder=7, label=source_name, **tf)
    ax.scatter([tgt[1]], [tgt[0]], s=120, marker="^", c=NAVY,
               edgecolors="white", linewidths=.8, zorder=7, label=target_name, **tf)
    ax.legend(loc="upper right", fontsize=8, framealpha=.92, facecolor="white")
    ax.set_title(f"Dispersion ensemble confidence area — {source_name} → {target_name}\n"
                 f"cell support across {n_sources} successful meteorological datasets",
                 fontsize=12, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_district_frequency_vs_distance(records, source_name="NPP", bin_km=200.0):
    """District-centroid distance against plume-passage frequency.

    Grey marks districts never reached, coloured circles mark reached districts,
    and the amber line is the mean frequency of all districts in each distance bin.
    """
    rows = [r for r in records
            if np.isfinite(float(r.get("distance_km", np.nan))) and
            np.isfinite(float(r.get("frequency", np.nan)))]
    fig, ax = plt.subplots(figsize=(10.6, 5.8), dpi=115)
    if not rows:
        ax.text(0.5, 0.5, "No Malaysian district data", ha="center", va="center",
                transform=ax.transAxes)
        ax.axis("off")
    else:
        x = np.asarray([r["distance_km"] for r in rows], float)
        y = np.asarray([r["frequency"] * 100.0 for r in rows], float)
        hit = y > 0
        ax.scatter(x[~hit], y[~hit], marker="x", s=24, color="#aebbc4", alpha=0.75,
                   label=f"No passage ({int((~hit).sum())} districts)", zorder=2)
        if hit.any():
            sc = ax.scatter(x[hit], y[hit], c=y[hit], cmap="turbo", vmin=0,
                            vmax=max(1.0, float(np.nanmax(y[hit]))),
                            s=46, edgecolor="white", linewidth=0.55, alpha=0.9,
                            label=f"Plume passage ({int(hit.sum())} districts)", zorder=4)
            cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
            cb.set_label("Passage frequency (% of successful runs)", fontsize=8)
            cb.ax.tick_params(labelsize=7)

        width = max(float(bin_km), 25.0)
        lo = math.floor(float(np.nanmin(x)) / width) * width
        hi = math.ceil(float(np.nanmax(x)) / width) * width + width
        edges = np.arange(lo, hi + width * 0.1, width)
        centres = []; means = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x >= a) & (x < b)
            if m.any():
                centres.append((a + b) / 2.0); means.append(float(np.mean(y[m])))
        if centres:
            ax.plot(centres, means, "-o", color=AMBER, lw=2.2, ms=5,
                    markeredgecolor="white", label=f"All-district mean ({width:g}-km bins)",
                    zorder=5)

        # Identify the most frequently reached districts without overcrowding the plot.
        leaders = sorted((r for r in rows if r["frequency"] > 0),
                         key=lambda r: (-r["frequency"], r["distance_km"]))[:6]
        for j, r in enumerate(leaders):
            ax.annotate(r["district"], (r["distance_km"], r["frequency"] * 100.0),
                        xytext=(5, 6 + (j % 2) * 7), textcoords="offset points",
                        fontsize=7, color=INK, alpha=0.9)
        ax.set_xlabel("Great-circle distance: source → district centroid (km)")
        ax.set_ylabel("Plume-passage frequency (% of successful runs)")
        ax.set_ylim(bottom=-max(1.0, float(np.nanmax(y)) * 0.04))
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
        ax.set_title(f"District plume-passage frequency vs distance — {source_name}\n"
                     "Each district is represented by its GADM level-2 centroid",
                     fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_reach_timeline(timeline, source_name="NPP", target_name="Malaysia"):
    """Per-run reach/no-reach timeline: green = plume reached the receptor, grey = did
    not, red = run failed."""
    n = len(timeline)
    fig, ax = plt.subplots(figsize=(10.6, 2.6), dpi=115)
    for i, (stamp, reached) in enumerate(timeline):
        c = "#2e9e5b" if reached else ("#c9d3da" if reached is False else "#d23b3b")
        ax.bar(i, 1, width=1.0, color=c, edgecolor="white", linewidth=0.3)
    n_reach = sum(1 for _, r in timeline if r)
    ax.set_yticks([]); ax.set_ylim(0, 1)
    step = max(1, n // 14)
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels([timeline[i][0] for i in range(0, n, step)], rotation=45,
                       ha="right", fontsize=7)
    ax.set_xlim(-0.5, n - 0.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2e9e5b", label="reached"),
                       Patch(color="#c9d3da", label="did not reach"),
                       Patch(color="#d23b3b", label="run failed")],
              fontsize=8, loc="upper right", ncol=3, framealpha=0.9)
    ax.set_title(f"Reach timeline — {n_reach}/{n} runs reached {target_name}",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_coverage_vs_accident_date(coverage_timeline, source_name="NPP",
                                   threshold_pct=0.1):
    """Plot each scenario's plume area against its simulated accident start date.

    ``coverage_timeline`` contains ``(date label, area_km2_or_None)``. Failed runs
    are retained as red crosses at the baseline rather than being interpreted as
    zero-area plumes.
    """
    import datetime as dt
    import matplotlib.dates as mdates

    points = []
    for stamp, area in coverage_timeline or []:
        try:
            when = dt.datetime.strptime(str(stamp), "%Y-%m-%d %H:%M")
        except ValueError:
            try:
                when = dt.datetime.fromisoformat(str(stamp))
            except ValueError:
                continue
        try:
            value = float(area) if area is not None else np.nan
        except (TypeError, ValueError):
            value = np.nan
        points.append((when, value))
    if not points:
        return None
    points.sort(key=lambda p: p[0])
    dates = [p[0] for p in points]
    areas = np.asarray([p[1] for p in points], dtype=float)
    valid = np.isfinite(areas)

    fig, ax = plt.subplots(figsize=(10.8, 4.8), dpi=115)
    ax.plot(dates, np.ma.masked_invalid(areas), color="#2f64b5", lw=1.9,
            marker="o", ms=4.5, label="Covered area")
    if np.any(valid):
        ax.fill_between(dates, 0, np.ma.masked_invalid(areas), color="#2f64b5", alpha=0.10)
        mean_area = float(np.mean(areas[valid]))
        ax.axhline(mean_area, color="#2e9e5b", ls="--", lw=1.3,
                   label=f"Mean = {mean_area:,.1f} km²")
        imax = int(np.nanargmax(areas))
        ax.annotate(f"max {areas[imax]:,.1f} km²", (dates[imax], areas[imax]),
                    xytext=(5, 8), textcoords="offset points", fontsize=8,
                    color="#173f73", fontweight="bold")
    failed = [dates[i] for i in range(len(dates)) if not valid[i]]
    if failed:
        ax.scatter(failed, np.zeros(len(failed)), marker="x", s=42, linewidths=1.5,
                   color="#d23b3b", label=f"Failed run ({len(failed)})", zorder=5)
    locator = mdates.AutoDateLocator(minticks=4, maxticks=12)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel("Nuclear accident start date (UTC)", fontsize=9)
    ax.set_ylabel("Area covered (km²)", fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(True, color="#e2eaee", lw=0.6)
    ax.legend(fontsize=8, loc="best", framealpha=0.9)
    ax.set_title(f"Area covered vs Nuclear accident date — {source_name}\n"
                 f"Plume threshold ≥ {float(threshold_pct):g}% of each run's peak",
                 fontsize=11, fontweight="bold", color=INK)
    fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_corr_heatmap(pred_labels, out_labels, R, title="Weather ↔ dispersion correlation"):
    """Diverging heatmap of Pearson r (rows = weather predictors, cols = dispersion
    outcomes). R[i][j] in [-1,1] or None."""
    nr = len(pred_labels); nc = len(out_labels)
    M = np.array([[(np.nan if (v is None) else float(v)) for v in row] for row in R], dtype=float)
    fig, ax = plt.subplots(figsize=(1.6 + 1.55 * nc, 1.4 + 0.62 * nr), dpi=120)
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(nc)); ax.set_xticklabels(out_labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(nr)); ax.set_yticklabels(pred_labels, fontsize=8)
    for i in range(nr):
        for j in range(nc):
            v = M[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                        color=("white" if abs(v) > 0.6 else INK), fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Pearson r", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_corr_scatter(x, y, xlabel, ylabel, r=None, rho=None):
    """Scatter of one weather predictor vs one dispersion outcome with an OLS trend."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y); x = x[m]; y = y[m]
    fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=120)
    ax.scatter(x, y, s=34, color=TEAL, edgecolor="white", linewidth=0.6, alpha=0.85, zorder=3)
    if len(x) >= 2 and np.ptp(x) > 0:
        b, a = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, a + b * xs, color=AMBER, lw=2.0, zorder=2)
    sub = []
    if r is not None:
        sub.append(f"Pearson r = {r:+.2f}")
    if rho is not None:
        sub.append(f"Spearman ρ = {rho:+.2f}")
    ax.set_xlabel(xlabel, fontsize=9); ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title("  |  ".join(sub) if sub else "", fontsize=10, fontweight="bold", color=INK)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# ===================== Eulerian (grid) advection-diffusion dispersion =====================
def _interp2d(glats, glons, F, LAT, LON):
    """Bilinear-interpolate an ERA5 field F(glats,glons) onto the (LAT,LON) mesh.
    Handles descending latitude/longitude axes."""
    gy = np.asarray(glats, float); gx = np.asarray(glons, float); F = np.asarray(F, float)
    if gy[0] > gy[-1]:
        gy = gy[::-1]; F = F[::-1, :]
    if gx[0] > gx[-1]:
        gx = gx[::-1]; F = F[:, ::-1]
    yi = np.clip(np.searchsorted(gy, LAT), 1, len(gy) - 1)
    xi = np.clip(np.searchsorted(gx, LON), 1, len(gx) - 1)
    y0 = gy[yi - 1]; y1 = gy[yi]; x0 = gx[xi - 1]; x1 = gx[xi]
    ty = (LAT - y0) / np.where(y1 > y0, y1 - y0, 1.0)
    tx = (LON - x0) / np.where(x1 > x0, x1 - x0, 1.0)
    F00 = F[yi - 1, xi - 1]; F01 = F[yi - 1, xi]; F10 = F[yi, xi - 1]; F11 = F[yi, xi]
    return (F00 * (1 - tx) * (1 - ty) + F01 * tx * (1 - ty)
            + F10 * (1 - tx) * ty + F11 * tx * ty)


def eulerian_advdiff_grid(src_lat, src_lon, u_ms, v_ms, run_hours=120.0,
                          span_deg=35.0, n=140, K=5000.0, half_life_h=192.0,
                          H_mix=1000.0, v_dep=0.005, Q=1.0,
                          Ugrid=None, Vgrid=None, glats=None, glons=None):
    """Fixed-grid (Eulerian) solution of the 2-D advection-diffusion equation for a
    continuous point release, vertically integrated over the mixing layer:

        dC/dt + u dC/dx + v dC/dy = K (d2C/dx2 + d2C/dy2) + S - (lambda + v_dep/H) C

    Solved by explicit finite differences: first-order UPWIND advection (stable for the
    sign of the local wind), central-difference diffusion, a CFL-limited time step, a
    continuous source at the release cell, radioactive decay (lambda) and a dry-deposition
    sink (v_dep/H). Wind may be a spatially-varying ERA5 field (Ugrid,Vgrid on glats,glons)
    or a uniform mean (u_ms,v_ms). Returns (LON, LAT, C, U, V, meta)."""
    lons = np.linspace(src_lon - span_deg, src_lon + span_deg, n)
    lats = np.linspace(src_lat - span_deg, src_lat + span_deg, n)
    LON, LAT = np.meshgrid(lons, lats)
    kx = 111320.0 * math.cos(src_lat * math.pi / 180.0); ky = 110570.0
    dx = abs(lons[1] - lons[0]) * kx; dy = abs(lats[1] - lats[0]) * ky   # metres
    if Ugrid is not None and Vgrid is not None and glats is not None:
        U = _interp2d(glats, glons, Ugrid, LAT, LON)
        V = _interp2d(glats, glons, Vgrid, LAT, LON)
        wind_kind = "ERA5 spatially-varying field"
    else:
        U = np.full_like(LON, float(u_ms)); V = np.full_like(LON, float(v_ms))
        wind_kind = "uniform mean wind"
    umax = float(max(np.abs(U).max(), np.abs(V).max(), 0.1))
    dt_adv = 0.40 * min(dx, dy) / umax
    dt_dif = 0.20 * min(dx, dy) ** 2 / max(K, 1e-6)
    dt = min(dt_adv, dt_dif, 1800.0)
    total = float(run_hours) * 3600.0
    n_steps = int(total / dt) + 1
    if n_steps > 3500:                         # keep runtime bounded
        n_steps = 3500; dt = total / n_steps
    lam = math.log(2.0) / (half_life_h * 3600.0)
    kdep = max(v_dep, 0.0) / max(H_mix, 1.0)
    sj = int(np.abs(lats - src_lat).argmin()); si = int(np.abs(lons - src_lon).argmin())
    S_inc = float(Q) * dt / (dx * dy * max(H_mix, 1.0))
    decay = math.exp(-(lam + kdep) * dt)
    C = np.zeros((n, n), dtype=float)
    Up = np.maximum(U, 0.0); Un = np.minimum(U, 0.0)
    Vp = np.maximum(V, 0.0); Vn = np.minimum(V, 0.0)
    for _ in range(n_steps):
        # upwind advection (metre grid)
        dCdx_b = (C - np.roll(C, 1, axis=1)) / dx      # backward diff (for u>0)
        dCdx_f = (np.roll(C, -1, axis=1) - C) / dx     # forward  diff (for u<0)
        dCdy_b = (C - np.roll(C, 1, axis=0)) / dy
        dCdy_f = (np.roll(C, -1, axis=0) - C) / dy
        adv = -(Up * dCdx_b + Un * dCdx_f + Vp * dCdy_b + Vn * dCdy_f)
        lap = ((np.roll(C, 1, axis=1) + np.roll(C, -1, axis=1) - 2 * C) / dx ** 2
               + (np.roll(C, 1, axis=0) + np.roll(C, -1, axis=0) - 2 * C) / dy ** 2)
        C = C + dt * (adv + K * lap)
        C[sj, si] += S_inc                     # continuous release
        C *= decay                             # decay + deposition
        C[0, :] = 0.0; C[-1, :] = 0.0; C[:, 0] = 0.0; C[:, -1] = 0.0   # open boundaries
        np.maximum(C, 0.0, out=C)
    meta = {"dt_h": round(dt / 3600.0, 3), "n_steps": n_steps, "K": K,
            "dx_km": round(dx / 1000.0, 1), "grid_n": n, "wind": wind_kind,
            "v_dep": v_dep, "H_mix": H_mix, "half_life_h": half_life_h,
            "cmax": float(np.nanmax(C)) if np.isfinite(C).any() else 0.0}
    return LON, LAT, C, U, V, meta


def plot_eulerian(LON, LAT, C, U, V, src, target, src_name="NPP", target_name="Malaysia",
                  conc_at_target=None, reaches=False, meta=None):
    """Filled-contour of the Eulerian concentration field in the same visual style as the
    Gaussian plot, with a light wind-field quiver to show the transport that advected it."""
    fig = plt.figure(figsize=(10.6, 6.4), dpi=110)
    ax, tf = _dispersion_map_axes(
        fig, [LON.min(), LON.max(), LAT.min(), LAT.max()])
    # wind-field quiver (subsampled)
    try:
        sk = max(1, C.shape[0] // 22)
        ax.quiver(LON[::sk, ::sk], LAT[::sk, ::sk], U[::sk, ::sk], V[::sk, ::sk],
                  color="#7d94a3", alpha=0.55, scale=350, width=0.0018, zorder=2, **tf)
    except Exception:
        pass
    Cmax = float(np.nanmax(C)) if np.isfinite(C).any() else 0.0
    if Cmax > 0:
        Cn = C / Cmax
        lv = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
        cf = ax.contourf(LON, LAT, np.clip(Cn, 1e-6, 1.0), levels=lv,
                         cmap="turbo", alpha=0.72, extend="max", zorder=3, **tf)
        cb = fig.colorbar(cf, ax=ax, shrink=0.75, pad=0.02)
        cb.set_label("Relative column concentration (of max)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    ax.scatter([src[1]], [src[0]], s=150, marker="*", c=AMBER, edgecolors="white",
               linewidths=0.8, zorder=6, label=src_name, **tf)
    ax.scatter([target[1]], [target[0]], s=130, marker="^", c=NAVY, edgecolors="white",
               linewidths=0.8, zorder=6, label=target_name, **tf)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9, facecolor="white")
    sub = ""
    if meta:
        sub = f"grid {meta.get('grid_n')}² @ {meta.get('dx_km')} km  |  dt {meta.get('dt_h')} h × {meta.get('n_steps')} steps  |  K {meta.get('K'):.0f} m²/s"
    if conc_at_target is not None and Cmax > 0:
        sub += f"  |  receptor conc = {100.0 * conc_at_target / Cmax:.2g}% of max"
    sub += "  |  " + ("PLUME REACHES RECEPTOR" if reaches else "plume misses receptor")
    ax.set_title(f"Eulerian advection–diffusion footprint: {src_name} → {target_name}\n{sub}",
                 fontsize=11, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_pressure_gradient(times, sh, eq, sh_name="Siberian High", eq_name="Equator", meta=None):
    """Top: MSLP time series at the Siberian-High centre and the equatorial point.
    Bottom: their difference dP = P(SH) - P(Eq), whose slope over distance is the
    pressure-gradient force that drives the winter monsoon toward the tropics."""
    sh = np.asarray(sh, float); eq = np.asarray(eq, float)
    n = len(times); x = np.arange(n)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 6.2), dpi=115, sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(x, sh, color=NAVY, lw=1.9, label=sh_name)
    ax1.plot(x, eq, color=AMBER, lw=1.9, label=eq_name)
    ax1.set_ylabel("MSLP (hPa)", fontsize=9)
    ax1.legend(fontsize=8, loc="best", framealpha=0.9)
    ax1.grid(True, alpha=0.25, linewidth=0.6)
    ttl = "Siberian High → Equator sea-level pressure gradient"
    if meta:
        ttl += (f"\nΔP̄ = {meta.get('dP_mean'):.1f} hPa over {meta.get('dist_km'):.0f} km  |  "
                f"PGF ≈ {meta.get('pgf'):.2e} Pa/m  ({meta.get('accel'):.2e} m/s²)")
    ax1.set_title(ttl, fontsize=11, fontweight="bold", color=INK)
    dP = sh - eq
    ax2.fill_between(x, 0, dP, color=TEAL, alpha=0.45)
    ax2.plot(x, dP, color=TEAL, lw=1.5)
    ax2.axhline(0, color="#888", lw=0.7)
    if meta and meta.get("dP_mean") is not None:
        ax2.axhline(meta["dP_mean"], color=AMBER, lw=1.0, ls="--",
                    label=f"mean {meta['dP_mean']:.1f} hPa")
        ax2.legend(fontsize=7, loc="best", framealpha=0.9)
    ax2.set_ylabel("ΔP = SH − Eq (hPa)", fontsize=9)
    ax2.grid(True, alpha=0.25, linewidth=0.6)
    step = max(1, n // 12)
    ax2.set_xticks(x[::step])
    ax2.set_xticklabels([times[i] for i in range(0, n, step)], rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_persistence_index(rows, box_label="", title=None,
                           xlabel="Season", ylabel="Dimensionless index"):
    """Academic grouped diagnostic: constancy C, directional R and strict PI."""
    seasons = [r["season"] for r in rows]
    constancy = np.asarray([r.get("constancy", np.nan) for r in rows], float)
    resultant = np.asarray([r.get("resultant_r", np.nan) for r in rows], float)
    pis = np.asarray([r["pi"] for r in rows], float)
    threshold = 0.85
    x = np.arange(len(rows)); width = .23
    fig, ax = plt.subplots(figsize=(9.6, 5.5), dpi=140)
    bars_c = ax.bar(x - width, constancy, width, color="#5b7890", label="Wind constancy, C")
    bars_r = ax.bar(x, resultant, width, color="#b47a45", label="Directional agreement, R")
    bars_pi = ax.bar(x + width, pis, width, color="#3f6f5a", label="Strict PI = C × R")
    ax.axhline(threshold, color="#8f3f3f", lw=1.0, ls="--",
               label=f"Dominance threshold ({threshold:.2f})")
    ax.set_ylim(0, 1.08); ax.set_ylabel(ylabel or "Dimensionless index", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['season']}\n(n={r['n']})" for r in rows], fontsize=8)
    ax.set_xlabel(xlabel or "Season", fontsize=9)
    for bars in (bars_c, bars_r, bars_pi):
        ax.bar_label(bars, labels=[f"{bar.get_height():.2f}" for bar in bars],
                     fontsize=7, padding=2, rotation=90)
    for position, row in zip(x, rows):
        direction = (f"{row['dominant_deg']:.0f}° {row.get('compass','')}"
                     if row.get("dominant_deg") is not None else "NA")
        ax.text(position, .025, f"Dir: {direction}", ha="center", va="bottom",
                fontsize=7, color="#30383d")
    ttl = title or "Seasonal corridor wind-persistence diagnostics"
    if box_label:
        ttl += f"\n{box_label}"
    ax.set_title(ttl, fontsize=11.5, fontweight="bold", color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(.5, -.14), borderaxespad=0)
    _academic_axis(ax)
    fig.text(.995, .005, "PI near 1 requires both vector constancy and directional agreement near 1.",
             ha="right", fontsize=7, color="#59656c")
    fig.tight_layout(rect=(0, .12, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_cumulative_dose_activity(lat, lon, vals, src, target,
                                  src_name="NPP", target_name="Malaysia",
                                  title=None, subtitle="", extent=None,
                                  alpha=0.01):
    """Cumulative effective dose in the same density style as dispersion activity.

    A deliberately low alpha lets neighbouring/overlapping exposed-grid markers
    accumulate visually; isolated dose points stay faint while dense exposure
    regions become stronger. Values retain the activity-map quartile colours.
    """
    return plot_dose_frame(
        lat, lon, vals, src, target,
        field="Cumulative effective dose", time_label=subtitle,
        src_name=src_name, target_name=target_name,
        alpha=float(alpha), point_size=30, extent=extent, unit="mSv",
        title=title, fixed_log_ticks=CUMULATIVE_DOSE_LEGEND_MSV)


def plot_persistence_timeseries(rows, box_label="", threshold=.85, title=None,
                                xlabel="Time (UTC)", ylabel="Strict PI (C × R)"):
    """Strict corridor PI time series with readable short- and long-term trends."""
    if not rows:
        return None
    import datetime as dt
    dates = [dt.datetime.strptime(f"{r['date']}{int(r['time']):04d}", "%Y%m%d%H%M")
             for r in rows]
    values = np.asarray([r.get("pi", np.nan) for r in rows], float)
    constancy = np.asarray([r.get("constancy", np.nan) for r in rows], float)
    resultant = np.asarray([r.get("resultant_r", np.nan) for r in rows], float)
    colours = {"NEM":"#d9edf3", "IM1":"#fff0cf", "SWM":"#ddf1e4", "IM2":"#eee0ef"}

    # Infer the ERA5 sampling interval, then smooth by physical time rather than
    # a hard-coded number of records.  The weighted convolution ignores NaNs.
    gaps_h = np.asarray([(dates[i] - dates[i - 1]).total_seconds() / 3600.0
                         for i in range(1, len(dates))], float)
    gaps_h = gaps_h[np.isfinite(gaps_h) & (gaps_h > 0)]
    step_h = float(np.median(gaps_h)) if gaps_h.size else 3.0

    def moving_average(a, hours):
        width = max(1, int(round(float(hours) / max(step_h, .01))))
        width = min(width, len(a))
        kernel = np.ones(width, dtype=float)
        good = np.isfinite(a)
        numerator = np.convolve(np.where(good, a, 0.0), kernel, mode="same")
        denominator = np.convolve(good.astype(float), kernel, mode="same")
        return np.divide(numerator, denominator, out=np.full(len(a), np.nan),
                         where=denominator >= max(1.0, width * .5))

    pi_24h = moving_average(values, 24.0)
    c_24h = moving_average(constancy, 24.0)
    r_24h = moving_average(resultant, 24.0)
    span_days = ((dates[-1] - dates[0]).total_seconds() / 86400.0) if len(dates) > 1 else 0.0
    pi_7d = moving_average(values, 24.0 * 7.0) if span_days >= 14.0 else None

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11.6, 7.2), dpi=140,
                                  sharex=True, gridspec_kw={"height_ratios": [2.15, 1.0]})

    # Light seasonal background blocks retain the seasonal context without noisy
    # point-by-point colours.  Boundaries are drawn only when the season changes.
    block_start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i].get("season") != rows[block_start].get("season"):
            season = rows[block_start].get("season", "")
            right = dates[i] if i < len(dates) else dates[-1]
            ax.axvspan(dates[block_start], right, color=colours.get(season, "#eef2f4"),
                       alpha=.38, lw=0, zorder=0)
            ax2.axvspan(dates[block_start], right, color=colours.get(season, "#eef2f4"),
                        alpha=.38, lw=0, zorder=0)
            ax.text(dates[block_start], 1.015, season, fontsize=7, color="#52656f",
                    ha="left", va="bottom")
            block_start = i

    ax.plot(dates, values, color="#81939c", lw=.65, alpha=.42,
            label=f"Raw PI ({step_h:g}-hourly)", zorder=1)
    ax.plot(dates, pi_24h, color="#087f8c", lw=2.25,
            label="24-hour moving mean", zorder=3)
    if pi_7d is not None:
        ax.plot(dates, pi_7d, color="#172f45", lw=2.8,
                label="7-day trend", zorder=4)
    ax.axhline(float(threshold), color="#a52a35", ls="--", lw=1.15,
               label=f"Dominant threshold ({threshold:.2f})", zorder=2)
    # Highlight only persistence sustained by the daily smoother, rather than
    # isolated high-frequency spikes.
    ax.fill_between(dates, float(threshold), 1.0, where=pi_24h >= float(threshold),
                    color="#2e9e5b", alpha=.13, interpolate=True, zorder=1)
    ax.set_ylim(0, 1.06); ax.set_ylabel(ylabel or "Strict PI (C × R)")
    _academic_axis(ax, "(a)"); ax.legend(ncol=2, fontsize=7.5, loc="lower left", frameon=False)
    ax.set_title((title or "Temporal evolution of the strict corridor wind Persistence Index")+"\n" + box_label,
                 fontweight="bold", color=INK, loc="left", fontsize=11.5)

    ax2.plot(dates, c_24h, color="#246f8b", lw=1.55, label="24-h constancy C")
    ax2.plot(dates, r_24h, color="#b26131", lw=1.55, label="24-h directional R")
    ax2.set_ylim(0, 1.03); ax2.set_ylabel("Diagnostic component")
    ax2.set_xlabel(xlabel or "Time (UTC)"); _academic_axis(ax2, "(b)")
    ax2.legend(ncol=2, fontsize=7.5, loc="lower left", frameon=False)
    fig.text(.995, .005, "Shading above the threshold is based on the 24-h moving mean, not isolated samples.",
             ha="right", fontsize=7, color="#59656c")
    fig.autofmt_xdate(); fig.tight_layout(rect=(0, .025, 1, 1))
    buf=io.BytesIO(); fig.savefig(buf,format="png",bbox_inches="tight",facecolor="white")
    plt.close(fig); return buf.getvalue()


def plot_traj_stability(rows, label=""):
    """Bulk Richardson number (left axis) and environmental lapse rate (right axis) at
    each point along the trajectory. Stable points are shaded green. Ri>=0.25 or a
    sub-adiabatic lapse rate (<5.5 K/km) => stable (turbulence suppressed)."""
    x = [r["age_h"] for r in rows]
    ri = [(r["ri"] if r.get("ri") is not None else np.nan) for r in rows]
    elr = [(r["elr"] if r.get("elr") is not None else np.nan) for r in rows]
    fig, ax = plt.subplots(figsize=(10.6, 4.6), dpi=115)
    for r in rows:                                   # shade stable segments
        if r.get("stable"):
            ax.axvspan(r["age_h"] - 0.4, r["age_h"] + 0.4, color="#2e9e5b", alpha=0.10, zorder=0)
    l1, = ax.plot(x, ri, color=NAVY, lw=1.8, marker="o", ms=3.2, label="Bulk Richardson Ri", zorder=3)
    ax.axhline(0.25, color=NAVY, ls="--", lw=0.9, alpha=0.6)
    ax.text(x[0] if x else 0, 0.28, "Ri$_c$=0.25 (stable above)", fontsize=7, color=NAVY)
    ax.set_ylabel("Bulk Richardson number", color=NAVY, fontsize=9)
    ax.set_xlabel("trajectory age (h)", fontsize=9)
    ax2 = ax.twinx()
    l2, = ax2.plot(x, elr, color=AMBER, lw=1.6, marker="s", ms=3.0, label="Lapse rate (K/km)", zorder=3)
    ax2.axhline(9.8, color=AMBER, ls=":", lw=0.9, alpha=0.7)
    ax2.text(x[-1] if x else 0, 9.85, "DALR 9.8", fontsize=7, color="#8a6d3b", ha="right")
    ax2.set_ylabel("Env. lapse rate (K/km)", color=AMBER, fontsize=9)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=8, loc="best", framealpha=0.9)
    ax.set_title("Stability along the trajectory: bulk Richardson + lapse rate"
                 + (f" — {label}" if label else ""), fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_rain_ratio(rows, name_a="Malaysia", name_b="SCS", title=None,
                    xlabel="Season", ylabel="Total precipitation (mm)"):
    """Academic two-panel seasonal precipitation totals and their dimensionless ratio."""
    a = [r["total_a"] for r in rows]; b = [r["total_b"] for r in rows]
    x = np.arange(len(rows)); w = 0.38
    ratio = np.asarray([r.get("ratio", np.nan) for r in rows], float)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.6, 7.0), dpi=140, sharex=True,
                                  gridspec_kw={"height_ratios": [1.55, 1]})
    bars_a = ax.bar(x - w / 2, a, w, color="#1f5a78", edgecolor="white", label=name_a)
    bars_b = ax.bar(x + w / 2, b, w, color="#b0783c", edgecolor="white", label=name_b)
    ax.set_xticks(x)
    ax.set_ylabel(ylabel or "Total precipitation (mm)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", frameon=False, ncol=2)
    ax.bar_label(bars_a, fmt="%.1f", fontsize=7, padding=2)
    ax.bar_label(bars_b, fmt="%.1f", fontsize=7, padding=2)
    ax.set_title(title or f"Seasonal area-mean precipitation: {name_a} and {name_b}",
                 fontsize=11.5, fontweight="bold", color=INK, loc="left")
    _academic_axis(ax, "(a)")
    ax2.plot(x, ratio, color="#3f6f5a", marker="o", ms=5, lw=1.5)
    ax2.axhline(1.0, color="#4c555a", lw=1.0, ls="--", label="Equal precipitation")
    ax2.fill_between(x, 1.0, ratio, where=np.isfinite(ratio) & (ratio >= 1),
                     color="#1f5a78", alpha=.12)
    ax2.fill_between(x, 1.0, ratio, where=np.isfinite(ratio) & (ratio < 1),
                     color="#b0783c", alpha=.12)
    for i, value in enumerate(ratio):
        if np.isfinite(value): ax2.text(i, value, f" {value:.2f}", fontsize=7, va="bottom")
    ax2.set_ylabel(f"Ratio: {name_a} / {name_b}", fontsize=9)
    ax2.set_xticks(x); ax2.set_xticklabels([f"{r['season']}\n(n={r['n']})" for r in rows], fontsize=8)
    ax2.set_xlabel(xlabel or "Season", fontsize=9)
    ax2.legend(frameon=False, fontsize=8, loc="best"); _academic_axis(ax2, "(b)")
    fig.text(.995, .005, "Ratio > 1 indicates greater accumulated precipitation over box A.",
             ha="right", fontsize=7, color="#59656c")
    fig.tight_layout(rect=(0, .025, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_rain_ratio_timeseries(rows, name_a="Malaysia", name_b="SCS", title=None,
                               xlabel="Date (UTC)", ylabel=None):
    """Plot the daily precipitation ratio A/B over the selected date range."""
    ratio = np.asarray([
        float(r["ratio"]) if r.get("ratio") is not None else np.nan
        for r in rows
    ], dtype=float)
    import datetime as dt
    x = [dt.datetime.fromisoformat(str(row["date"])) for row in rows]
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=140)

    finite = np.isfinite(ratio)
    if finite.any():
        ax.plot(x, ratio, color="#829099", linewidth=.8, marker="o", markersize=2.4,
                alpha=.55, label=f"Daily {name_a}/{name_b}")
        smooth = np.full(len(ratio), np.nan)
        for index in range(len(ratio)):
            lo=max(0,index-3);hi=min(len(ratio),index+4);window=ratio[lo:hi]
            if np.isfinite(window).sum()>=3:smooth[index]=np.nanmedian(window)
        ax.plot(x, smooth, color="#1f5a78", linewidth=2.0,
                label="7-day centred median")
        ax.fill_between(x, 1.0, ratio, where=finite & (ratio >= 1.0),
                        color=TEAL, alpha=0.18, interpolate=True)
        ax.fill_between(x, 1.0, ratio, where=finite & (ratio < 1.0),
                        color=AMBER, alpha=0.18, interpolate=True)
    else:
        ax.text(0.5, 0.5, "No finite daily ratios", transform=ax.transAxes,
                ha="center", va="center", color=INK)
    ax.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.1,
               label="Equal precipitation (ratio = 1)")

    if len(rows):
        import matplotlib.dates as mdates
        locator=mdates.AutoDateLocator(minticks=4,maxticks=10);ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel(xlabel or "Date (UTC)", fontsize=9)
    ax.set_ylabel(ylabel or f"Daily precipitation ratio\n{name_a} / {name_b}", fontsize=9)
    ax.set_title(title or f"Temporal variability of the daily precipitation ratio: {name_a} / {name_b}",
                 fontsize=11.5, fontweight="bold", color=INK, loc="left")
    _academic_axis(ax); ax.legend(fontsize=8, loc="best", frameon=False)
    fig.text(.995, .005, "Gaps denote outliers or days with an unreliable near-zero denominator.",
             ha="right", fontsize=7, color="#59656c")
    fig.tight_layout(rect=(0, .025, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_domain_verification(stations, cell_lat, cell_lon, tgt, target_name="Malaysia"):
    """Map of the plume contour cells with the OGIMET stations that fall under them,
    coloured by how well ERA5 2-D surface wind matches the observed wind direction
    (green ≤30° RMSE, amber ≤60°, red >60°, grey = no obs)."""
    fig = plt.figure(figsize=(10.6, 6.6), dpi=110)
    allx = list(cell_lon) + [s["lon"] for s in stations] + [tgt[1]]
    ally = list(cell_lat) + [s["lat"] for s in stations] + [tgt[0]]
    pad = 2.0
    ax, tf = _dispersion_map_axes(
        fig, [min(allx) - pad, max(allx) + pad, min(ally) - pad, max(ally) + pad])
    trans = ccrs.PlateCarree()._as_mpl_transform(ax) if HAS_CARTOPY else ax.transData
    ax.scatter(cell_lon, cell_lat, s=7, c="#c78f34", alpha=0.32,
               label="plume contour cells", zorder=2, **tf)

    def _col(r):
        if r is None:
            return "#888"
        return "#2e9e5b" if r <= 30 else ("#e0a94e" if r <= 60 else "#c0603a")
    for s in stations:
        ax.scatter([s["lon"]], [s["lat"]], s=95, marker="^", c=_col(s.get("wdir_rmse")),
                   edgecolors="white", linewidths=0.8, zorder=5, **tf)
        ax.annotate(s["name"], (s["lon"], s["lat"]), xytext=(3, 3), textcoords="offset points",
                    fontsize=6.5, color=INK, xycoords=trans, zorder=6)
    ax.scatter([tgt[1]], [tgt[0]], s=130, marker="*", c=NAVY, edgecolors="white",
               linewidths=0.8, zorder=6, label=target_name, **tf)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9, facecolor="white")
    ax.set_title("Domain verification — OGIMET stations under the plume contour\n"
                 "colour = ERA5 2-D surface vs observed wind-direction RMSE "
                 "(green ≤30°, amber ≤60°, red >60°)",
                 fontsize=11, fontweight="bold", color=INK)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


_MP_COLORS = ["#0f3b54", "#c78f34", "#2e9e5b", "#8a4b8a", "#1f6f8b", "#b23b3b",
              "#5a6f2a", "#c0603a"]


def plot_multipoint(times, labels, arrays, ylabel, unit="", dP_pair=None, pgf_meta=None,
                    title=None, xlabel="Time (UTC)", ylabel_override=None):
    """Publication-style multi-point weather series and optional pressure contrast."""
    import datetime as dt
    n = len(times)
    try:
        x = [dt.datetime.fromisoformat(str(value).replace("Z", "")) for value in times]
    except (TypeError, ValueError):
        x = np.arange(n)
    two = dP_pair is not None
    if two:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.1), dpi=140, sharex=True,
                                      gridspec_kw={"height_ratios": [1.75, 1]})
    else:
        fig, ax = plt.subplots(figsize=(11.2, 5.4), dpi=140)
    for i, (lab, arr) in enumerate(zip(labels, arrays)):
        values = np.asarray(arr, float)
        ax.plot(x, values, lw=1.35, color=ACADEMIC_COLORS[i % len(ACADEMIC_COLORS)],
                label=f"{lab} (mean={np.nanmean(values):.2f})")
    auto_ylabel=f"{ylabel}" + (f" ({unit})" if unit else "")
    ax.set_ylabel(ylabel_override or auto_ylabel, fontsize=9)
    ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(.5, 1.01),
              frameon=False, ncol=min(max(len(labels), 1), 3))
    _academic_axis(ax, "(a)" if two else None)
    ttl = title or f"Multi-point weather comparison: {ylabel}"
    if two and pgf_meta:
        ttl += (f"\nMean pressure contrast = {pgf_meta.get('dP_mean'):.1f} {unit}; "
                f"separation = {pgf_meta.get('dist_km'):.0f} km; "
                f"PGF = {pgf_meta.get('pgf'):.2e} Pa m$^{{-1}}$")
    ax.set_title(ttl, fontsize=11.5, fontweight="bold", color=INK, loc="left", pad=28)
    if two:
        i, j = dP_pair
        d = np.asarray(arrays[i], float) - np.asarray(arrays[j], float)
        mean_d = float(np.nanmean(d)); sd_d = float(np.nanstd(d))
        ax2.fill_between(x, mean_d - sd_d, mean_d + sd_d, color="#1f5a78", alpha=.12,
                         label=r"Mean $\pm$ 1 SD")
        ax2.plot(x, d, color="#1f5a78", lw=1.15, label=r"$\Delta P(t)$")
        ax2.axhline(0, color="#4c555a", lw=0.8)
        if pgf_meta and pgf_meta.get("dP_mean") is not None:
            ax2.axhline(pgf_meta["dP_mean"], color="#9b4d4d", lw=1.0, ls="--",
                        label=f"Mean = {pgf_meta['dP_mean']:.2f} {unit}")
        ax2.set_ylabel(f"{labels[i]} $-$ {labels[j]} ({unit})", fontsize=9)
        ax2.set_xlabel(xlabel or "Time (UTC)", fontsize=9); _academic_axis(ax2, "(b)")
        ax2.legend(frameon=False, fontsize=7.5, ncol=3, loc="best")
    else:
        ax.set_xlabel(xlabel or "Time (UTC)", fontsize=9)
    if n and not isinstance(x, np.ndarray):
        import matplotlib.dates as mdates
        target = ax2 if two else ax
        target.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
        target.xaxis.set_major_formatter(mdates.ConciseDateFormatter(target.xaxis.get_major_locator()))
    fig.text(.995, .005, f"ERA5; n={n} timestamps; robust outliers shown as gaps",
             ha="right", va="bottom", fontsize=7, color="#59656c")
    fig.tight_layout(rect=(0, .025, 1, 1))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_weather_drivers(factors, title=""):
    """Horizontal 'driver' chart: each weather factor scored 0–1 for how FAVOURABLE it
    is for transporting the release toward the receptor (green ≥0.5, red <0.5), with the
    actual value annotated. Makes the weather→dispersion link visible at a glance."""
    n = len(factors)
    fig, ax = plt.subplots(figsize=(9.4, 1.0 + 0.62 * n), dpi=115)
    ys = list(range(n))[::-1]
    for y, f in zip(ys, factors):
        fav = max(0.0, min(1.0, float(f["favor"])))
        c = OK if fav >= 0.5 else "#c0603a"
        ax.barh(y, fav, color=c, edgecolor="white", height=0.62, zorder=2)
        ax.text(0.012, y, f["name"], va="center", ha="left", fontsize=9.5,
                color="white", fontweight="bold", zorder=3)
        ax.text(min(fav + 0.02, 1.0), y, f.get("detail", ""), va="center", ha="left",
                fontsize=8.5, color=INK)
    ax.axvline(0.5, color="#888", ls="--", lw=0.9)
    ax.set_xlim(0, 1.28); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([])
    ax.set_xlabel("← unfavourable      |      favourable for transport toward receptor →",
                  fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold", color=INK)
    ax.grid(True, axis="x", alpha=0.2, linewidth=0.6)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_fullsim_weather_timeseries(rows, title="Source weather and turbulence"):
    """Four-panel time series of the weather variables driving a full simulation."""
    n = len(rows); x = np.arange(n)
    labels = [r.get("timestamp", str(i)) for i, r in enumerate(rows)]
    fig, axes = plt.subplots(4, 1, figsize=(11.2, 9.0), dpi=115, sharex=True)

    def arr(key):
        return np.asarray([r.get(key, np.nan) for r in rows], float)

    wind = arr("wind_speed"); ustar = arr("ustar_ms")
    axes[0].plot(x, wind, color=NAVY, lw=1.5, label="10 m wind speed")
    axes[0].set_ylabel("Wind (m/s)", color=NAVY)
    ax0b = axes[0].twinx()
    ax0b.plot(x, ustar, color=AMBER, lw=1.45, label="ERA5 friction velocity u*")
    ax0b.set_ylabel("u* (m/s)", color=AMBER)
    lines = axes[0].lines + ax0b.lines
    axes[0].legend(lines, [q.get_label() for q in lines], fontsize=8, loc="upper right")

    axes[1].plot(x, arr("blh_m"), color=TEAL, lw=1.5)
    axes[1].fill_between(x, 0, arr("blh_m"), color=TEAL, alpha=0.15)
    axes[1].set_ylabel("PBL height (m)")

    axes[2].plot(x, arr("temp_c"), color="#c0603a", lw=1.5, label="2 m temperature")
    axes[2].set_ylabel("Temperature (°C)", color="#c0603a")
    ax2b = axes[2].twinx()
    ax2b.plot(x, arr("msl_hpa"), color=NAVY, lw=1.2, label="MSL pressure")
    ax2b.set_ylabel("MSL pressure (hPa)", color=NAVY)
    lines = axes[2].lines + ax2b.lines
    axes[2].legend(lines, [q.get_label() for q in lines], fontsize=8, loc="upper right")

    axes[3].bar(x, arr("precip_mm"), color="#4b93b5", width=0.82)
    axes[3].set_ylabel("Precipitation (mm)")
    axes[3].set_xlabel("Time (UTC)")
    if n:
        step = max(1, n // 12)
        ticks = np.arange(0, n, step)
        axes[3].set_xticks(ticks)
        axes[3].set_xticklabels([labels[i] for i in ticks], rotation=40,
                                ha="right", fontsize=7.5)
    for ax in axes:
        ax.grid(True, alpha=0.22, linewidth=0.6)
    fig.suptitle(title, fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()
