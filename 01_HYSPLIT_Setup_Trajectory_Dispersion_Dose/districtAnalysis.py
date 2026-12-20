# -*- coding: utf-8 -*-
"""
districtAnalysis.py -- pure-Python (no geopandas/shapely) reader for the GADM
Malaysia district shapefile + point-in-polygon assignment of HYSPLIT
concentration/deposition points, and an affected-district summary.

Shapefile: WGS84 lon/lat polygons (GADM level 2). Only depends on the stdlib
(struct) + numpy + matplotlib (already used by the app).
"""
import os, struct, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

INK = "#152430"; NAVY = "#0f3b54"; AMBER = "#c78f34"
DOSE_CMAP = [(0.00, 0.70, 0.00), (0.60, 0.85, 0.00), (1.00, 0.70, 0.00), (1.00, 0.10, 0.10)]


# ----------------------------------------------------------------- DBF reader
def _read_dbf(path):
    with open(path, "rb") as f:
        hdr = f.read(32)
        nrec = struct.unpack("<I", hdr[4:8])[0]
        hsize = struct.unpack("<H", hdr[8:10])[0]
        fields = []
        while f.tell() < hsize - 1:
            fd = f.read(32)
            if not fd or fd[0:1] == b"\r":
                break
            name = fd[0:11].split(b"\x00")[0].decode("latin1")
            flen = fd[16]
            fields.append((name, flen))
        f.seek(hsize)
        recs = []
        for _ in range(nrec):
            rec = f.read(1 + sum(fl for _, fl in fields))
            if len(rec) < 1:
                break
            row = {}; off = 1
            for nm, fl in fields:
                raw = rec[off:off + fl]
                try:
                    row[nm] = raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    row[nm] = raw.decode("latin1").strip()
                off += fl
            recs.append(row)
    return recs


# ----------------------------------------------------------------- SHP reader
def _read_shp_polygons(path):
    with open(path, "rb") as f:
        data = f.read()
    polys = []            # list of list-of-rings; each ring = list of (lon,lat)
    pos = 100             # skip header
    n = len(data)
    while pos + 8 <= n:
        # record header (big-endian): record number, content length (16-bit words)
        _rn, clen = struct.unpack(">ii", data[pos:pos + 8])
        pos += 8
        rec_end = pos + clen * 2
        if rec_end > n:
            break
        shptype = struct.unpack("<i", data[pos:pos + 4])[0]
        if shptype != 5:                      # not a polygon (e.g. null)
            polys.append([]); pos = rec_end; continue
        p = pos + 4
        p += 32                               # skip bbox (4 doubles)
        nparts, npoints = struct.unpack("<ii", data[p:p + 8]); p += 8
        parts = struct.unpack("<%di" % nparts, data[p:p + 4 * nparts]); p += 4 * nparts
        pts = struct.unpack("<%dd" % (2 * npoints), data[p:p + 16 * npoints])
        rings = []
        for k in range(nparts):
            a = parts[k]; b = parts[k + 1] if k + 1 < nparts else npoints
            ring = [(pts[2 * i], pts[2 * i + 1]) for i in range(a, b)]
            rings.append(ring)
        polys.append(rings)
        pos = rec_end
    return polys


def read_districts(shp_path, name_field="NAME_2", state_field="NAME_1"):
    """Return list of districts: {name, state, rings, bbox}."""
    dbf = os.path.splitext(shp_path)[0] + ".dbf"
    attrs = _read_dbf(dbf) if os.path.exists(dbf) else []
    polys = _read_shp_polygons(shp_path)
    out = []
    for i, rings in enumerate(polys):
        if not rings:
            continue
        xs = [x for r in rings for (x, y) in r]; ys = [y for r in rings for (x, y) in r]
        if not xs:
            continue
        a = attrs[i] if i < len(attrs) else {}
        out.append({"name": a.get(name_field, f"D{i}"),
                    "state": a.get(state_field, ""),
                    "rings": rings,
                    "bbox": (min(xs), min(ys), max(xs), max(ys))})
    return out


# --------------------------------------------------- point-in-polygon (ray)
def _pt_in_ring(x, y, ring):
    inside = False; n = len(ring); j = n - 1
    for i in range(n):
        xi, yi = ring[i]; xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def point_in_district(x, y, d):
    xmin, ymin, xmax, ymax = d["bbox"]
    if x < xmin or x > xmax or y < ymin or y > ymax:
        return False
    # even-odd across all rings handles islands + holes
    c = False
    for ring in d["rings"]:
        if _pt_in_ring(x, y, ring):
            c = not c
    return c


def assign_points(lats, lons, districts):
    """Return array of district index per point (-1 if none). bbox-prefiltered."""
    lats = np.asarray(lats, float); lons = np.asarray(lons, float)
    # global Malaysia bbox prefilter
    gx0 = min(d["bbox"][0] for d in districts); gy0 = min(d["bbox"][1] for d in districts)
    gx1 = max(d["bbox"][2] for d in districts); gy1 = max(d["bbox"][3] for d in districts)
    idx = np.full(len(lats), -1, dtype=int)
    for k in range(len(lats)):
        x = lons[k]; y = lats[k]
        if x < gx0 or x > gx1 or y < gy0 or y > gy1:
            continue
        for di, d in enumerate(districts):
            if point_in_district(x, y, d):
                idx[k] = di; break
    return idx


def assign_points_fast(lats, lons, districts):
    """Vectorised equivalent of :func:`assign_points` using Matplotlib Path.

    The former ray-casting loop evaluated every point against Python polygon
    edges.  CDUMP archives repeatedly contain tens of thousands of grid points;
    Path.contains_points performs the same even/odd ring work in compiled code.
    """
    from matplotlib.path import Path
    lats = np.asarray(lats, float).ravel(); lons = np.asarray(lons, float).ravel()
    n = min(lats.size, lons.size)
    lats = lats[:n]; lons = lons[:n]
    result = np.full(n, -1, dtype=np.int32)
    if n == 0 or not districts:
        return result
    points = np.column_stack((lons, lats))
    for di, district in enumerate(districts):
        x0, y0, x1, y1 = district["bbox"]
        candidate = np.flatnonzero((result < 0) & (lons >= x0) & (lons <= x1) &
                                   (lats >= y0) & (lats <= y1))
        if candidate.size == 0:
            continue
        inside = np.zeros(candidate.size, dtype=bool)
        for ring in district["rings"]:
            if len(ring) >= 3:
                # XOR preserves the original even/odd handling of islands/holes.
                inside ^= Path(np.asarray(ring, float), closed=True).contains_points(
                    points[candidate], radius=1e-10)
        result[candidate[inside]] = di
    return result


def _stats(a):
    a = np.asarray(a, float); a = a[np.isfinite(a) & (a > 0)]
    if a.size == 0:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {"n": int(a.size), "mean": float(a.mean()),
            "min": float(a.min()), "max": float(a.max())}


def analyze(lats, lons, dep, conc, districts):
    """Assign points and summarise affected districts.
    dep, conc = per-point ground-deposition and air-concentration values."""
    lats = np.asarray(lats, float); lons = np.asarray(lons, float)
    dep = np.asarray(dep, float); conc = np.asarray(conc, float)
    idx = assign_points(lats, lons, districts)
    rows = []
    for di, d in enumerate(districts):
        sel = idx == di
        if not sel.any():
            continue
        dsel = dep[sel]; csel = conc[sel]
        npts = int(((dsel > 0) | (csel > 0)).sum())
        if npts == 0:
            continue
        # Keep the GADM array index so downstream joins do not rely on district
        # names (the same district name can occur in more than one state).
        rows.append({"di": di, "district": d["name"], "state": d["state"], "n_points": npts,
                     "deposition": _stats(dsel), "concentration": _stats(csel)})
    rows.sort(key=lambda r: -(r["deposition"]["max"] or r["concentration"]["max"] or 0))
    return {"n_affected": len(rows), "rows": rows, "idx": idx}


# ------------------------------------------------------------------- mapping
def plot_district_map(districts, lats, lons, vals, affected_names, src, target,
                      species="", src_name="NPP", target_name="Malaysia"):
    """Draw Malaysia districts (affected shaded), overlay HYSPLIT points coloured
    by quartile of `vals` at points inside the country."""
    from matplotlib.colors import ListedColormap, BoundaryNorm
    lats = np.asarray(lats, float); lons = np.asarray(lons, float); vals = np.asarray(vals, float)
    gx0 = min(d["bbox"][0] for d in districts); gy0 = min(d["bbox"][1] for d in districts)
    gx1 = max(d["bbox"][2] for d in districts); gy1 = max(d["bbox"][3] for d in districts)
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=115)
    aff = set(affected_names)
    patches_bg = []; patches_aff = []
    for d in districts:
        for ring in d["rings"]:
            if len(ring) < 3:
                continue
            poly = MplPolygon(ring, closed=True)
            (patches_aff if d["name"] in aff else patches_bg).append(poly)
    ax.add_collection(PatchCollection(patches_bg, facecolor="#eef2f5", edgecolor="#b9c6cf",
                                      linewidths=0.3, zorder=1))
    ax.add_collection(PatchCollection(patches_aff, facecolor="#fbe6c8", edgecolor="#c78f34",
                                      linewidths=0.5, zorder=2))
    # points inside country bbox with value > 0
    inb = (lons >= gx0) & (lons <= gx1) & (lats >= gy0) & (lats <= gy1) & np.isfinite(vals) & (vals > 0)
    if inb.sum() >= 4:
        v = vals[inb]; q = np.quantile(v, [0.25, 0.5, 0.75])
        cat = np.ones(v.shape); cat[v > q[0]] = 2; cat[v > q[1]] = 3; cat[v > q[2]] = 4
        oi = np.argsort(v)
        cmap = ListedColormap(DOSE_CMAP); norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
        ax.scatter(lons[inb][oi], lats[inb][oi], c=cat[oi], cmap=cmap, norm=norm,
                   s=26, alpha=0.5, linewidths=0, zorder=4)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, ticks=[1, 2, 3, 4], shrink=0.7, pad=0.01)
        cb.ax.set_yticklabels([f"≤{q[0]:.1e}", f"≤{q[1]:.1e}", f"≤{q[2]:.1e}", f">{q[2]:.1e}"], fontsize=7)
        cb.set_label(f"{species} quartile", fontsize=8)
    elif inb.any():
        ax.scatter(lons[inb], lats[inb], c="#2e9e5b", s=20, alpha=0.6, zorder=4)
    if gx0 <= target[1] <= gx1 and gy0 <= target[0] <= gy1:
        ax.scatter([target[1]], [target[0]], s=120, marker="^", c=NAVY,
                   edgecolors="white", linewidths=0.7, zorder=6, label=target_name)
    ax.set_xlim(gx0 - 0.5, gx1 + 0.5); ax.set_ylim(gy0 - 0.5, gy1 + 0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude", fontsize=9); ax.set_ylabel("Latitude", fontsize=9)
    ax.set_title(f"Affected Malaysian districts - {species}   ({len(aff)} districts)",
                 fontsize=12, fontweight="bold", color=INK)
    ax.grid(True, color="#e6eef2", lw=0.4)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def to_csv(rows):
    hdr = ["district", "state", "zone", "n_points", "dep_n", "dep_mean", "dep_min", "dep_max",
           "conc_n", "conc_mean", "conc_min", "conc_max",
           "cum_dose_mSv", "avg_rate_mSvh"]
    out = [",".join(hdr)]
    for r in rows:
        d = r["deposition"]; c = r["concentration"]
        out.append(",".join(str(x) for x in [r["district"], r["state"], r.get("zone", ""), r["n_points"],
                    d["n"], d["mean"], d["min"], d["max"],
                    c["n"], c["mean"], c["min"], c["max"],
                    r.get("cum_dose", ""), r.get("avg_rate", "")]))
    return "\n".join(out)


def _centroid(d):
    xs = [x for r in d["rings"] for (x, y) in r]; ys = [y for r in d["rings"] for (x, y) in r]
    return (sum(xs) / len(xs), sum(ys) / len(ys)) if xs else (None, None)


def plot_top5_map(districts, top_idx, cum_by_idx, src, tgt, source_name="NPP",
                  target_name="Malaysia"):
    """Map of the top-5 affected districts (filled) with a dot per district coloured by
    mean cumulative effective dose (mSv) — matches the requested figure."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon
    gx0 = min(d["bbox"][0] for d in districts); gy0 = min(d["bbox"][1] for d in districts)
    gx1 = max(d["bbox"][2] for d in districts); gy1 = max(d["bbox"][3] for d in districts)
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=115)
    topset = set(top_idx)
    bg = []; hi = []
    for i, d in enumerate(districts):
        for ring in d["rings"]:
            if len(ring) < 3:
                continue
            (hi if i in topset else bg).append(MplPolygon(ring, closed=True))
    ax.add_collection(PatchCollection(bg, facecolor="#eef2f5", edgecolor="#c4d0d8",
                                      linewidths=0.3, zorder=1))
    ax.add_collection(PatchCollection(hi, facecolor="#f6c9c4", edgecolor="#d23b3b",
                                      linewidths=0.7, zorder=2, alpha=0.85))
    vals = [cum_by_idx.get(di, 0.0) for di in top_idx]
    xs = []; ys = []
    for di in top_idx:
        cx, cy = _centroid(districts[di])
        xs.append(cx); ys.append(cy)
    if xs and any(v > 0 for v in vals):
        sc = ax.scatter(xs, ys, c=vals, cmap="viridis", s=120, edgecolors="#1a1a1a",
                        linewidths=0.8, zorder=5)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label("Mean cumulative effective dose (mSv)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    for di, cx, cy in zip(top_idx, xs, ys):
        if cx is not None:
            ax.annotate(districts[di]["name"], (cx, cy), fontsize=7.5, fontweight="bold",
                        color="#101418", xytext=(4, 4), textcoords="offset points", zorder=6)
    ax.set_xlim(gx0 - 0.4, gx1 + 0.4); ax.set_ylim(gy0 - 0.4, gy1 + 0.4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude", fontsize=9); ax.set_ylabel("Latitude", fontsize=9)
    ax.set_title("Geographical locations of top 5 affected districts", fontsize=12,
                 fontweight="bold", color=INK)
    ax.grid(True, color="#e9eff3", lw=0.4)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_vulnerability_map(districts, vuln, erms, suggested, radius_km, src,
                           source_name="NPP", suggestion_area_radius_km=None,
                           suggestion_area_color="#7257c5",
                           risk_weights=None,
                           erms_label="Locked existing ERMS"):
    """Malaysia districts shaded by vulnerability, with existing ERMS station
    markers and suggested new ERMS locations overlaid.

    ``suggestion_area_radius_km`` optionally draws a translucent planning envelope
    around each suggested centroid. It is deliberately separate from ``radius_km``:
    the former communicates siting flexibility, while the latter remains the
    detector-coverage radius used by the objective function.
    """
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon, Patch
    import math
    gx0 = min(d["bbox"][0] for d in districts); gy0 = min(d["bbox"][1] for d in districts)
    gx1 = max(d["bbox"][2] for d in districts); gy1 = max(d["bbox"][3] for d in districts)
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=115, constrained_layout=True)
    vby = {v["di"]: v["vulnerability"] for v in vuln}
    vmax = max(vby.values()) if vby else 1.0
    cmap = plt.cm.YlOrRd
    patches = []; colors = []
    for i, d in enumerate(districts):
        for ring in d["rings"]:
            if len(ring) < 3:
                continue
            patches.append(MplPolygon(ring, closed=True))
            colors.append(vby.get(i, 0.0))
    pc = PatchCollection(patches, cmap=cmap, edgecolor="#b9c6cf", linewidths=0.25, zorder=1)
    pc.set_array(np.array(colors)); pc.set_clim(0, vmax if vmax > 0 else 1.0)
    ax.add_collection(pc)
    cb = fig.colorbar(pc, ax=ax, shrink=0.8, pad=0.01)
    weights = risk_weights or {"frequency": 0.40, "dose": 0.30,
                               "population": 0.30}
    cb.set_label(
        "Combined risk index\n"
        f"({float(weights.get('frequency', 0.0)):.2f} frequency + "
        f"{float(weights.get('dose', 0.0)):.2f} dose + "
        f"{float(weights.get('population', 0.0)):.2f} population)",
        fontsize=8)
    cb.ax.tick_params(labelsize=7)

    def _ring(lat0, lon0, r_km, n=90):
        R = 6371.0; d = r_km / R; la1 = math.radians(lat0); lo1 = math.radians(lon0)
        b = np.radians(np.linspace(0, 360, n))
        la2 = np.arcsin(np.sin(la1) * math.cos(d) + math.cos(la1) * math.sin(d) * np.cos(b))
        lo2 = lo1 + np.arctan2(np.sin(b) * math.sin(d) * math.cos(la1),
                               math.cos(d) - math.sin(la1) * np.sin(la2))
        return np.degrees(la2), np.degrees(lo2)
    for e in (erms or []):
        ax.scatter([e["lon"]], [e["lat"]], s=55, marker="s", c="#15667f", edgecolors="white",
                   linewidths=0.6, zorder=5)
    for sug in (suggested or []):
        if suggestion_area_radius_km is not None and suggestion_area_radius_km > 0:
            ala, alo = _ring(sug["lat"], sug["lon"], suggestion_area_radius_km)
            ax.fill(alo, ala, facecolor=suggestion_area_color,
                    edgecolor=suggestion_area_color, linewidth=1.0,
                    alpha=0.18, zorder=2.5)
        rla, rlo = _ring(sug["lat"], sug["lon"], radius_km)
        ax.plot(rlo, rla, color="#e0a94e", lw=0.8, alpha=0.38, zorder=3)
        ax.scatter([sug["lon"]], [sug["lat"]], s=150, marker="*", c="#e0a94e",
                   edgecolors="#7a4d00", linewidths=0.8, zorder=6)
        ax.annotate(sug["name"], (sug["lon"], sug["lat"]), fontsize=7, fontweight="bold",
                    color="#101418", xytext=(4, 4), textcoords="offset points", zorder=7)
    from matplotlib.lines import Line2D
    handles = []
    if erms:
        handles.append(Line2D([0], [0], marker="s", color="w",
                              markerfacecolor="#15667f", markersize=8,
                              label=erms_label))
    if suggested:
        handles.append(Line2D([0], [0], marker="*", color="w",
                              markerfacecolor="#e0a94e", markersize=13,
                              label="ERMS reference centroid" if suggestion_area_radius_km
                              else "Optimized ERMS site"))
        if suggestion_area_radius_km is not None and suggestion_area_radius_km > 0:
            handles.append(Patch(facecolor=suggestion_area_color,
                                 edgecolor=suggestion_area_color, alpha=0.18,
                                 label=(f"Suggested siting area "
                                        f"({suggestion_area_radius_km:.0f} km radius)")))
    if suggested:
        handles.append(Line2D([0], [0], color="#e0a94e", alpha=0.65,
                              label=f"New-ERMS coverage radius ({radius_km:.0f} km)"))
    if handles:
        ax.legend(handles=handles, fontsize=8, loc="upper right", framealpha=0.9)
    ax.set_xlim(gx0 - 0.4, gx1 + 0.4); ax.set_ylim(gy0 - 0.4, gy1 + 0.4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude", fontsize=9); ax.set_ylabel("Latitude", fontsize=9)
    ax.set_title(f"Risk field & selected ERMS layout\n{source_name}",
                 fontsize=12, fontweight="bold", color=INK)
    ax.grid(True, color="#e9eff3", lw=0.4)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_district_metric(districts, values, title, colorbar_label,
                         cmap="YlOrRd", log_scale=False):
    """One choropleth value per GADM level-2 district."""
    from matplotlib.colors import LogNorm, Normalize
    if not districts:
        return None
    values = {int(k): max(float(v or 0.0), 0.0) for k, v in (values or {}).items()}
    positive = [v for v in values.values() if np.isfinite(v) and v > 0]
    gx0 = min(d["bbox"][0] for d in districts); gy0 = min(d["bbox"][1] for d in districts)
    gx1 = max(d["bbox"][2] for d in districts); gy1 = max(d["bbox"][3] for d in districts)
    fig, ax = plt.subplots(figsize=(10.8, 5.8), dpi=120)
    patches = []; colours = []
    for i, district in enumerate(districts):
        value = values.get(i, 0.0)
        for ring in district["rings"]:
            if len(ring) < 3:
                continue
            patches.append(MplPolygon(ring, closed=True)); colours.append(value)
    from matplotlib.colors import ListedColormap

    winter_rgb = plt.get_cmap("winter")(np.linspace(0, 1, 256))[:, :3]
    cm = ListedColormap(1.0 - winter_rgb, name="one_minus_winter")
    cm.set_bad("#edf1f3"); cm.set_under("#edf1f3")
    if log_scale and positive:
        vmin = min(positive); vmax = max(positive)
        if vmax <= vmin:
            vmin = max(vmin * 0.5, 1e-15); vmax = max(vmax, vmin * 2.0)
        norm = LogNorm(vmin=vmin, vmax=vmax)
        array = np.asarray([v if v > 0 else np.nan for v in colours], float)
    else:
        vmax = max(positive, default=1.0)
        norm = Normalize(vmin=0.0, vmax=vmax)
        array = np.asarray(colours, float)
    pc = PatchCollection(patches, cmap=cm, norm=norm, edgecolor="#9eacb5",
                         linewidths=0.3, zorder=1)
    pc.set_array(array); ax.add_collection(pc)
    cb = fig.colorbar(pc, ax=ax, shrink=0.82, pad=0.012)
    cb.set_label(colorbar_label, fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.set_xlim(gx0 - 0.35, gx1 + 0.35); ax.set_ylim(gy0 - 0.35, gy1 + 0.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude", fontsize=9); ax.set_ylabel("Latitude", fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold", color=INK)
    ax.grid(True, color="#e9eff3", lw=0.4)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()
