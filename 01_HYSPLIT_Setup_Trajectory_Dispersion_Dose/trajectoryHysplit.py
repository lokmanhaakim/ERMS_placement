# -*- coding: utf-8 -*-
"""
trajectoryHysplit.py
====================
Jana trajektori HYSPLIT dari input dashboard, bersihkan tdump, dan visualisasi.

Aliran:
  1. build_control(): bina fail CONTROL dari input (masa, lokasi, altitud, jam)
     -- blok data meteorologi (bil. fail + direktori/nama ARL) diambil semula
        dari CONTROL sedia ada dalam hysplit4/working supaya format kekal.
  2. run_hysplit(): jalankan hyts_std.exe dalam hysplit4/working (Windows).
  3. parse_tdump() + clean_tdump(): baca tdump -> lat, lon, elevation, distance.
  4. plot_topview() + plot_sideview(): pandangan atas & sisi (perubahan elevasi).

Nota: hyts_std.exe ialah Windows executable -> run pada mesin Windows anda.
      Parsing/pembersihan/visualisasi tdump berfungsi di mana-mana platform.
"""

import os
import io
import math
import subprocess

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


# --------------------------------------------------------------------------
# CONTROL
# --------------------------------------------------------------------------
def read_control_template(control_path):
    """Baca CONTROL sedia ada -> pulangkan blok met + tetapan lalai.
    Struktur CONTROL HYSPLIT:
      start(YY MM DD HH) / nloc / (lat lon alt)xn / runhours / vmotion /
      top / nmet / (dir,file)xnmet / outdir / outfile
    """
    with open(control_path, "rb") as fb:
        raw = fb.read().replace(b"\x00", b"")
    lines = [l.strip() for l in raw.decode("utf-8", "ignore").splitlines()
             if l.strip() != ""]
    if len(lines) < 8:
        raise ValueError("CONTROL tidak lengkap / rosak.")
    i = 0
    i += 1                       # start time
    nloc = int(lines[i].split()[0]); i += 1
    i += nloc                    # starting locations
    run_hours = int(lines[i].split()[0]); i += 1
    vmotion = lines[i].strip(); i += 1
    top = lines[i].strip(); i += 1
    nmet = int(lines[i].split()[0]); i += 1
    met = []
    for _ in range(nmet):
        if i + 1 >= len(lines):
            break                # CONTROL terpotong - guna apa yang ada
        d = lines[i]; i += 1
        fn = lines[i]; i += 1
        met.append((d, fn))
    outdir = lines[i] if i < len(lines) else "./"; i += 1
    outfile = lines[i] if i < len(lines) else "tdump"
    met_years = sorted({int(fn[3:5]) for (dd, fn) in met
                        if len(fn) >= 5 and fn[3:5].isdigit()})
    return {"run_hours": run_hours, "vmotion": vmotion, "top": top,
            "met": met, "met_years": met_years,
            "outdir": outdir, "outfile": outfile}


def required_met_files(year, mm, dd, hh, run_hours, met_dir):
    """Tentukan HANYA fail met ARL yang perlu untuk meliputi tempoh trajektori.
    Nama fail = ERA{YYMM}. Cth: 29 Mac 2023 -> 4 Apr 2023 = [ERA2303, ERA2304].
    Mengambil kira run_hours negatif (trajektori ke belakang)."""
    import datetime as _dt
    start = _dt.datetime(int(year), int(mm), int(dd), int(hh))
    end = start + _dt.timedelta(hours=int(run_hours))
    lo, hi = (start, end) if start <= end else (end, start)
    files = []
    y, m = lo.year, lo.month
    while (y, m) <= (hi.year, hi.month):
        files.append((met_dir, f"ERA{y % 100:02d}{m:02d}"))
        if m == 12:
            y += 1; m = 1
        else:
            m += 1
    return files


def build_control(year, mm, dd, hh, locations, run_hours,
                  template, outfile="tdump", met_files=None):
    """Bina teks CONTROL. locations = [(lat, lon, altitude_m), ...].
    met_files = senarai (dir, nama) fail met; jika None, jana ERAyymm dari
    direktori template (keserasian belakang). Pulangkan (teks_CONTROL, met_files)."""
    yy = int(year) % 100
    if met_files is None:
        met_dir = template["met"][0][0] if template.get("met") else "./"
        met_files = required_met_files(year, mm, dd, hh, run_hours, met_dir)
    L = []
    L.append(f"{yy:02d} {int(mm):02d} {int(dd):02d} {int(hh):02d}")
    L.append(str(len(locations)))
    for loc in locations:
        lat, lon = loc[0], loc[1]
        alt = loc[2] if len(loc) > 2 else 10.0
        L.append(f"{lat:.4f} {lon:.4f} {float(alt):.1f}")
    L.append(str(int(run_hours)))
    L.append(str(template.get("vmotion", 0)))
    L.append(str(template.get("top", 10000.0)))
    L.append(str(len(met_files)))
    for (d, fn) in met_files:
        L.append(d)
        L.append(fn)
    L.append("./")          # PENTING: tdump dihasilkan dalam folder semasa (working)
    L.append(outfile)
    return "\n".join(L) + "\n", met_files


def run_hysplit(working_dir, exe_path, timeout=600, output_file="tdump"):
    """Run ``hyts_std.exe`` and verify the output requested by CONTROL.

    ``output_file`` defaults to the normal ``tdump`` but clustering uses a unique
    name such as ``tdump2022010100`` for every start time.
    """
    if not os.path.exists(exe_path):
        return False, f"Executable tidak dijumpai: {exe_path}"
    try:
        proc = subprocess.run([exe_path], cwd=working_dir, timeout=timeout,
                              capture_output=True, text=True)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        tdump = os.path.join(working_dir, output_file)
        ok = os.path.exists(tdump) and (proc.returncode == 0 or os.path.getsize(tdump) > 0)
        return ok, log
    except subprocess.TimeoutExpired:
        return False, "HYSPLIT tamat masa (timeout)."
    except Exception as e:
        return False, f"Ralat menjalankan HYSPLIT: {e}"


# --------------------------------------------------------------------------
# tdump parse + clean
# --------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def parse_tdump(path):
    """Baca fail tdump HYSPLIT -> struktur trajektori."""
    with open(path, "rb") as fb:
        raw = fb.read().replace(b"\x00", b"")
    lines = [l.rstrip() for l in raw.decode("utf-8", "ignore").splitlines()
             if l.strip() != ""]
    i = 0
    ngrid = int(lines[i].split()[0]); i += 1
    i += ngrid                                   # rekod grid met
    parts = lines[i].split(); ntraj = int(parts[0])
    direction = parts[1] if len(parts) > 1 else ""
    vmotion = parts[2] if len(parts) > 2 else ""
    i += 1
    starts = []
    for _ in range(ntraj):
        s = lines[i].split(); i += 1
        # yr mo da hr lat lon height
        starts.append({"lat": float(s[4]), "lon": float(s[5]), "height": float(s[6])})
    vparts = lines[i].split(); nvar = int(vparts[0]); varnames = vparts[1:1+nvar]; i += 1
    pts = []
    for l in lines[i:]:
        f = l.split()
        if len(f) < 12:
            continue
        rec = {"traj": int(f[0]), "age": float(f[8]),
               "lat": float(f[9]), "lon": float(f[10]), "elev": float(f[11])}
        for k, name in enumerate(varnames):
            try:
                rec[name.lower()] = float(f[12 + k])
            except (IndexError, ValueError):
                pass
        pts.append(rec)
    return {"ntraj": ntraj, "direction": direction, "vmotion": vmotion,
            "starts": starts, "varnames": varnames, "points": pts}


def clean_tdump(parsed):
    """Bersihkan -> hanya traj, age, lat, lon, elevation, distance dari source.
    Pulangkan senarai baris (dict) tersusun ikut traj kemudian umur."""
    by = {}
    for p in parsed["points"]:
        by.setdefault(p["traj"], []).append(p)
    rows = []
    for tid in sorted(by):
        seq = sorted(by[tid], key=lambda r: abs(r["age"]))
        src = seq[0]
        for r in seq:
            rows.append({
                "trajectory": tid,
                "age_h": round(r["age"], 1),
                "latitude": round(r["lat"], 4),
                "longitude": round(r["lon"], 4),
                "elevation_m": round(r["elev"], 1),
                "distance_km": round(haversine_km(src["lat"], src["lon"],
                                                   r["lat"], r["lon"]), 3),
            })
    return rows


def clean_to_csv(rows):
    out = io.StringIO()
    out.write("trajectory,age_h,latitude,longitude,elevation_m,distance_km\n")
    for r in rows:
        out.write(f"{r['trajectory']},{r['age_h']},{r['latitude']},"
                  f"{r['longitude']},{r['elevation_m']},{r['distance_km']}\n")
    return out.getvalue()


# --------------------------------------------------------------------------
# Visualisasi
# --------------------------------------------------------------------------
def _map_axes(fig):
    """Create the shared geographic axes used by every trajectory plan view."""
    if HAS_CARTOPY:
        return fig.add_subplot(111, projection=ccrs.PlateCarree())
    return fig.add_subplot(111)


def _draw_landsea(ax, base_dir):
    if HAS_CARTOPY and hasattr(ax, "add_feature"):
        try:
            ax.add_feature(cfeature.OCEAN, facecolor="#dceaf1", zorder=0)
            ax.add_feature(cfeature.LAND, facecolor="#edf1e8", zorder=0)
            ax.add_feature(cfeature.COASTLINE, linewidth=.7,
                           edgecolor="#617984", zorder=1)
            ax.add_feature(cfeature.BORDERS, linewidth=.45,
                           edgecolor="#8498a2", zorder=1)
            gl = ax.gridlines(draw_labels=True, linewidth=.35, color="#9fb2bd",
                              alpha=.55, linestyle="--", zorder=.5)
            gl.top_labels = False; gl.right_labels = False
            gl.xlabel_style = {"size": 7}; gl.ylabel_style = {"size": 7}
            return True
        except Exception:
            pass
    import json
    p = os.path.join(base_dir, "point_data", "map_landsea.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as handle:
            m = json.load(handle)
        arr = np.array([[1 if c == "1" else 0 for c in r] for r in m["rows"]])
        lons = np.linspace(m["lon_left"], m["lon_right"], m["nlon"])
        lats = np.linspace(m["lat_top"], m["lat_bot"], m["nlat"])
        ax.contour(lons, lats, arr, levels=[0.5], colors="0.4", linewidths=0.7, zorder=1)
        return (lons, lats)
    except Exception:
        return None


def _by_traj(rows):
    d = {}
    for r in rows:
        d.setdefault(r["trajectory"], []).append(r)
    return d


def plot_topview(rows, base_dir=".", labels=None, receptor=None):
    """Pandangan atas (plan view): laluan lat/lon setiap trajektori."""
    d = _by_traj(rows)
    fig = plt.figure(figsize=(10, 8))
    ax = _map_axes(fig)
    _draw_landsea(ax, base_dir)
    cmap = plt.cm.tab10
    lat_all = [r["latitude"] for r in rows]; lon_all = [r["longitude"] for r in rows]
    for k, tid in enumerate(sorted(d)):
        seq = d[tid]
        la = [r["latitude"] for r in seq]; lo = [r["longitude"] for r in seq]
        lbl = (labels.get(tid) if labels else None) or f"Traj {tid}"
        ax.plot(lo, la, "-", color=cmap(k % 10), lw=1.8, zorder=3, label=lbl)
        ax.plot(lo[0], la[0], "*", color=cmap(k % 10), ms=16, mec="black", zorder=5)
        ax.plot(lo[-1], la[-1], "o", color=cmap(k % 10), ms=6, mec="black", zorder=5)
    if receptor:
        import matplotlib.patches as mpatches
        rname, (la0, la1, lo0, lo1) = receptor
        ax.add_patch(mpatches.Rectangle((lo0, la0), lo1 - lo0, la1 - la0,
                     fill=True, facecolor="#8b1a3a", alpha=0.13,
                     edgecolor="#8b1a3a", lw=1.6, zorder=2))
        ax.text(lo0, la1, "  " + rname + " (receptor)", color="#8b1a3a",
                fontsize=9, va="bottom", ha="left", weight="bold", zorder=6)
        lon_all += [lo0, lo1]; lat_all += [la0, la1]
    if lon_all and lat_all:
        mx = (max(lon_all) - min(lon_all)) * 0.1 + 0.5
        my = (max(lat_all) - min(lat_all)) * 0.1 + 0.5
        ax.set_xlim(min(lon_all) - mx, max(lon_all) + mx)
        ax.set_ylim(min(lat_all) - my, max(lat_all) + my)
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)")
    ax.set_title("HYSPLIT Trajectories - Plan View (top)\nstar = source, circle = end")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    return _png(fig)


def plot_sideview(rows, labels=None):
    """Pandangan sisi: elevasi (m) vs jarak dari sumber (km)."""
    d = _by_traj(rows)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cmap = plt.cm.tab10
    for k, tid in enumerate(sorted(d)):
        seq = sorted(d[tid], key=lambda r: r["distance_km"])
        dist = [r["distance_km"] for r in seq]; elev = [r["elevation_m"] for r in seq]
        lbl = (labels.get(tid) if labels else None) or f"Traj {tid}"
        ax.plot(dist, elev, "-o", color=cmap(k % 10), ms=3, lw=1.5, label=lbl)
    ax.set_xlabel("Distance from source (km)"); ax.set_ylabel("Elevation (m AGL)")
    ax.set_title("HYSPLIT Trajectories - Side View (elevation vs distance)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    return _png(fig)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
#  CUACA SEPANJANG TRAJEKTORI (weather along trajectory)
#  Setiap baris trajektori dijangka ada kunci: age_h, latitude, longitude,
#  elevation_m, distance_km, dan "wx" (nilai variable cuaca pada titik itu).
# --------------------------------------------------------------------------
def plot_traj_weather(rows_by_traj, var_label, unit, labels=None,
                      base_dir=".", circular=False):
    fig = plt.figure(figsize=(15, 6))
    ax1 = (fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
           if HAS_CARTOPY else fig.add_subplot(1, 2, 1))
    ax2 = fig.add_subplot(1, 2, 2)
    _draw_landsea(ax1, base_dir)

    allv = [r["wx"] for seq in rows_by_traj.values() for r in seq
            if r.get("wx") is not None and np.isfinite(r.get("wx"))]
    if allv:
        vmin, vmax = float(np.min(allv)), float(np.max(allv))
        if vmin == vmax:
            vmin -= 1; vmax += 1
    else:
        vmin, vmax = 0.0, 1.0
    cmap = ("Spectral_r" if "Temp" in var_label else
            "YlGnBu" if ("Precip" in var_label or "Humid" in var_label) else "viridis")

    sc = None
    lons_all = []; lats_all = []
    for k, tid in enumerate(sorted(rows_by_traj)):
        seq = rows_by_traj[tid]
        lo = [r["longitude"] for r in seq]; la = [r["latitude"] for r in seq]
        wx = [r.get("wx") for r in seq]; age = [r["age_h"] for r in seq]
        lons_all += lo; lats_all += la
        lbl = (labels.get(tid) if labels else None) or f"Traj {tid}"
        ax1.plot(lo, la, "-", color="0.6", lw=0.8, zorder=2)
        sc = ax1.scatter(lo, la, c=wx, cmap=cmap, vmin=vmin, vmax=vmax,
                         s=20, zorder=3, edgecolors="none")
        ax1.plot(lo[0], la[0], "*", color="black", ms=13, zorder=5)
        if circular:
            ax2.plot(age, wx, "o", ms=3.5, label=lbl)
        else:
            ax2.plot(age, wx, "-o", ms=3, lw=1.4, label=lbl)
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax1, pad=0.02, shrink=0.85)
        cb.set_label(f"{var_label} ({unit})")
    if lons_all:
        mx = (max(lons_all) - min(lons_all)) * 0.1 + 0.5
        my = (max(lats_all) - min(lats_all)) * 0.1 + 0.5
        ax1.set_xlim(min(lons_all) - mx, max(lons_all) + mx)
        ax1.set_ylim(min(lats_all) - my, max(lats_all) + my)
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.set_title(f"Laluan trajektori diwarnakan ikut {var_label}\n(* = sumber)")
    ax1.grid(True, alpha=0.3); ax1.set_aspect("equal", adjustable="datalim")

    ax2.set_xlabel("Umur trajektori (jam)"); ax2.set_ylabel(f"{var_label} ({unit})")
    ax2.set_title(f"{var_label} sepanjang trajektori")
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=9)
    fig.suptitle("Cuaca sepanjang trajektori HYSPLIT", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _png(fig)


def traj_weather_csv(rows_by_traj, var_key):
    out = io.StringIO()
    out.write("trajectory,age_h,latitude,longitude,elevation_m,distance_km,"
              + var_key + "\n")
    for tid in sorted(rows_by_traj):
        for r in rows_by_traj[tid]:
            wx = r.get("wx")
            wxs = ("" if wx is None or not np.isfinite(wx) else f"{wx:.4f}")
            out.write(f"{tid},{r['age_h']},{r['latitude']},{r['longitude']},"
                      f"{r['elevation_m']},{r['distance_km']},{wxs}\n")
    return out.getvalue()


# --------------------------------------------------------------------------
#  PENJAJARAN ANTARA TRAJEKTORI (trajectory-trajectory alignment)
#  Ukur sejauh mana dua trajektori bergerak SELARI (arah pergerakan sama).
#  1 = betul-betul selari (arah gerakan identik pada setiap langkah);
#  0 = tiada kaitan arah; -1 = arah bertentangan.
#  Kaedah: purata kosinus sudut antara vektor anjakan (east-north) berpadanan.
# --------------------------------------------------------------------------
def _unit_disp(seq):
    vs = []
    for i in range(len(seq) - 1):
        la0, lo0 = seq[i]["latitude"], seq[i]["longitude"]
        la1, lo1 = seq[i + 1]["latitude"], seq[i + 1]["longitude"]
        meanlat = math.radians((la0 + la1) / 2.0)
        dx = (lo1 - lo0) * math.cos(meanlat)   # timur
        dy = (la1 - la0)                        # utara
        n = math.hypot(dx, dy)
        vs.append((dx / n, dy / n) if n > 1e-9 else None)
    return vs


def trajectory_alignment(rows_by_traj, labels=None):
    ids = sorted(rows_by_traj)
    disp = {}
    for tid in ids:
        seq = sorted(rows_by_traj[tid], key=lambda r: r["age_h"])
        disp[tid] = _unit_disp(seq)
    m = len(ids)
    mat = [[float("nan")] * m for _ in range(m)]
    for a in range(m):
        for b in range(m):
            va, vb = disp[ids[a]], disp[ids[b]]
            L = min(len(va), len(vb))
            cs = [va[i][0] * vb[i][0] + va[i][1] * vb[i][1]
                  for i in range(L) if va[i] is not None and vb[i] is not None]
            if cs:
                mat[a][b] = round(sum(cs) / len(cs), 4)
    names = [(labels.get(ids[i]) if labels else None) or f"Traj {ids[i]}"
             for i in range(m)]
    return {"ids": ids, "names": names, "alignment": mat}


def ensemble_consistency(rows_by_traj, labels=None):
    """Metrik keseluruhan menguji KESELARIAN + KONSISTENSI semua trajektori.
    Pada setiap langkah masa, ambil vektor arah pergerakan (unit) SEMUA trajektori,
    kira panjang paduan (resultant) R vektor-vektor itu. R=1 bermakna semua
    trajektori bergerak arah yang SAMA (selari) pada langkah itu. Purata R
    merentas semua langkah = indeks konsistensi ensemble (0..1).
    Juga: purata penjajaran berpasangan (off-diagonal matriks alignment).
    """
    ids = sorted(rows_by_traj)
    if len(ids) < 2:
        return {"n_traj": len(ids),
                "ensemble_consistency": float("nan"),
                "mean_pairwise_alignment": float("nan"),
                "interpretation": "Need >= 2 trajectories."}
    disp = {}
    for tid in ids:
        seq = sorted(rows_by_traj[tid], key=lambda r: r["age_h"])
        disp[tid] = _unit_disp(seq)
    maxlen = max(len(v) for v in disp.values())
    Rs = []
    for i in range(maxlen):
        vecs = [disp[t][i] for t in ids if i < len(disp[t]) and disp[t][i] is not None]
        if len(vecs) < 2:
            continue
        mx = sum(v[0] for v in vecs) / len(vecs)
        my = sum(v[1] for v in vecs) / len(vecs)
        Rs.append(math.hypot(mx, my))
    ens = round(sum(Rs) / len(Rs), 4) if Rs else float("nan")
    # purata penjajaran berpasangan
    al = trajectory_alignment(rows_by_traj, labels)
    m = len(al["ids"])
    offs = [al["alignment"][a][b] for a in range(m) for b in range(m)
            if a != b and al["alignment"][a][b] == al["alignment"][a][b]]
    mpa = round(sum(offs) / len(offs), 4) if offs else float("nan")
    if ens == ens:
        interp = ("Highly parallel & consistent" if ens >= 0.9 else
                  "Moderately parallel" if ens >= 0.6 else
                  "Weakly parallel" if ens >= 0.3 else "Divergent / inconsistent")
    else:
        interp = "-"
    return {"n_traj": len(ids), "ensemble_consistency": ens,
            "mean_pairwise_alignment": mpa, "interpretation": interp}


# ===========================================================================
# CONCENTRATION / DISPERSION (hycs_std.exe -> cdump -> con2asc -> ASCII)
# Builds a standard HYSPLIT concentration CONTROL for Cs-137 + I-131.
# ===========================================================================
def build_conc_control(start, src, run_hours, met_files, outfile,
                       emit_hours=None, top_model=10000.0,
                       grid_spacing=(0.05, 0.05), grid_span=(90.0, 90.0),
                       levels=(0, 10, 20, 30), sample_interval=(0, 3, 0),
                       emit_rate=1.0, pollutants=None):
    """Write a concentration CONTROL file (2 pollutants: C137, I131).
    start = (YY, MM, DD, HH); src = (lat, lon, height_magl);
    met_files = list of (dir, name). Returns the CONTROL text."""
    yy, mm, dd, hh = start
    lat, lon, hgt = src
    if emit_hours is None:
        emit_hours = abs(int(run_hours))
    L = []
    L.append(f"{yy:02d} {mm:02d} {dd:02d} {hh:02d}")     # start time
    L.append("1")                                         # #starting locations
    L.append(f"{lat:.2f} {lon:.2f} {hgt:.2f}")            # lat lon height
    L.append(f"{int(run_hours)}")                         # total run hours
    L.append("0")                                         # vertical motion (0=data)
    L.append(f"{top_model:.1f}")                          # top of model domain
    if not pollutants:
        pollutants = [
            {"id": "C137", "rate": emit_rate, "emit_hours": emit_hours,
             "particle": "1.0 1.0 1.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
             "wet": "0.0 8.0E-05 8.0E-05", "halflife": "10960.0", "resusp": "0.0"},
            {"id": "I131", "rate": emit_rate, "emit_hours": emit_hours,
             "particle": "0.0 0.0 0.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
             "wet": "1.0E-3 4.0E-05 4.0E-05", "halflife": "8.0", "resusp": "0.0"},
        ]
    for _p in pollutants:
        if _p.get("emit_hours") is None:
            _p["emit_hours"] = emit_hours
    L.append(f"{len(met_files)}")                         # # met files
    for d, name in met_files:
        dd_ = d if d.endswith("/") or d.endswith("\\") else d + "/"
        L.append(dd_)                                     # met directory
        L.append(name)                                    # met file name
    # ---- pollutants ----
    L.append(f"{len(pollutants)}")                        # # pollutants
    for _p in pollutants:
        L.append(str(_p["id"])[:4])                       # 4-char id
        _rv = float(_p["rate"])
        if abs(_rv) >= 1e5 or (0 < abs(_rv) < 1e-3):
            _rs = f"{_rv:.3E}"
        else:
            _rs = f"{_rv:g}"; _rs = _rs if ("." in _rs or "E" in _rs.upper()) else _rs + ".0"
        L.append(_rs)                                     # emission rate (/h)
        L.append(f"{int(_p['emit_hours'])}")              # hours of emission
        L.append(f"{yy:02d} {mm:02d} {dd:02d} {hh:02d} 00")  # release start
    # ---- concentration grid ----
    L.append("1")                                         # # grids
    L.append("0.00 0.00")                                 # centre (0,0 -> at source)
    L.append(f"{grid_spacing[0]:.2f} {grid_spacing[1]:.2f}")
    L.append(f"{grid_span[0]:.1f} {grid_span[1]:.1f}")
    L.append("./")                                        # output dir
    L.append(outfile)                                     # output name (cdump)
    L.append(f"{len(levels)}")                            # # vertical levels
    L.append(" ".join(str(int(v)) for v in levels))      # level heights
    L.append("00 00 00 00 00")                            # sampling start
    L.append("00 00 00 00 00")                            # sampling stop
    L.append(f"{sample_interval[0]:02d} {sample_interval[1]:02d} {sample_interval[2]:02d}")
    # ---- deposition (one block per pollutant) ----
    L.append(f"{len(pollutants)}")
    for _p in pollutants:
        L.append(str(_p["particle"]))     # particle: dia(um) dens(g/cc) shape
        L.append(str(_p["drydep"]))       # dry deposition + gas params
        L.append(str(_p["wet"]))          # wet removal (Henry, in-cloud, below-cloud)
        L.append(str(_p["halflife"]))     # radioactive half-life (days)
        L.append(str(_p["resusp"]))       # resuspension
    text = "\n".join(L) + "\n"
    return text


def write_conc_control(control_path, text):
    with open(control_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def run_hycs(working_dir, exe_path, timeout=1800, stream=True, tag="hycs_std"):
    """Run hycs_std.exe in working_dir. Returns (ok, log). cdump expected in dir.
    When stream=True the executable's live output (met loading, hour-by-hour progress)
    is echoed to the server terminal AND captured, so the user can watch HYSPLIT run."""
    import subprocess, time
    if not os.path.exists(exe_path):
        return False, f"hycs_std.exe not found: {exe_path}"
    try:
        if stream:
            t0 = time.time()
            print(f"[HYSPLIT] {tag}: starting ...", flush=True)
            proc = subprocess.Popen([exe_path], cwd=working_dir, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            lines = []
            for ln in proc.stdout:
                ln = ln.rstrip()
                print(f"   [{tag}] {ln}", flush=True); lines.append(ln)
            proc.wait(timeout=60)
            log = "\n".join(lines)
            print(f"[HYSPLIT] {tag}: done rc={proc.returncode} ({time.time()-t0:.0f}s)", flush=True)
        else:
            proc = subprocess.run([exe_path], cwd=working_dir, timeout=timeout,
                                  capture_output=True, text=True)
            log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as e:
        return False, f"Run error (hycs_std is a Windows executable): {e}"
    return True, log


def run_con2asc(working_dir, exe_path, cdump="cdump", single=True, timeout=600):
    """Convert cdump -> ASCII via con2asc.exe. Returns (ok, out_path, log)."""
    import subprocess, glob
    if not os.path.exists(exe_path):
        return False, None, f"con2asc.exe not found: {exe_path}"
    args = [exe_path, "-i" + cdump]
    if single:
        args.append("-s")            # single output file cdump.txt
    try:
        proc = subprocess.run(args, cwd=working_dir, timeout=timeout,
                              capture_output=True, text=True)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as e:
        return False, None, f"con2asc run error: {e}"
    # find the produced text file
    cand = os.path.join(working_dir, cdump + ".txt")
    if os.path.exists(cand):
        return True, cand, log
    txts = sorted(glob.glob(os.path.join(working_dir, cdump + "*")),
                  key=os.path.getmtime, reverse=True)
    txts = [t for t in txts if t.lower().endswith(".txt") or "_" in os.path.basename(t)]
    return (True, txts[0], log) if txts else (False, None, log)


def parse_conc_ascii(path):
    """Robustly parse a con2asc ASCII/CSV file to (lats, lons, conc_total).
    Handles: CSV with a header containing LAT/LON, or whitespace numeric columns
    of the form [<date ints...>] LAT LON CONC1 CONC2 ..."""
    import csv as _csv
    lats = []; lons = []; conc = []
    with open(path, "r", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    if not lines:
        return [], [], []
    # try CSV-with-header
    header = lines[0]
    delim = "," if header.count(",") >= 2 else None
    if delim and ("lat" in header.lower() and "lon" in header.lower()):
        cols = [c.strip() for c in header.split(",")]
        low = [c.lower() for c in cols]
        ilat = low.index("lat") if "lat" in low else next(i for i, c in enumerate(low) if "lat" in c)
        ilon = low.index("lon") if "lon" in low else next(i for i, c in enumerate(low) if "lon" in c)
        # concentration columns = numeric columns other than date/lat/lon
        for ln in lines[1:]:
            parts = [p.strip() for p in ln.split(",")]
            try:
                la = float(parts[ilat]); lo = float(parts[ilon])
            except Exception:
                continue
            tot = 0.0
            for j in range(max(ilat, ilon) + 1, len(parts)):
                try:
                    tot += max(float(parts[j]), 0.0)
                except Exception:
                    pass
            lats.append(la); lons.append(lo); conc.append(tot)
        return lats, lons, conc
    # whitespace numeric format
    for ln in lines:
        toks = ln.split()
        vals = []
        ok = True
        for t in toks:
            try:
                vals.append(float(t))
            except Exception:
                ok = False; break
        if not ok or len(vals) < 3:
            continue
        # find lat/lon: scan for a token in [-90,90] followed by one in [-181,361]
        idx = None
        for k in range(len(vals) - 1):
            a, b = vals[k], vals[k + 1]
            if -90.0 <= a <= 90.0 and -181.0 <= b <= 361.0 and (a != int(a) or b != int(b)):
                idx = k; break
        if idx is None:
            # fallback: assume first 4 are date ints, then lat lon
            if len(vals) >= 6:
                idx = 4
            else:
                continue
        la = vals[idx]; lo = vals[idx + 1]
        tot = sum(max(v, 0.0) for v in vals[idx + 2:])
        lats.append(la); lons.append(lo); conc.append(tot)
    return lats, lons, conc


def parse_con2asc_frames(path):
    """Parse a con2asc ASCII/CSV concentration file into per-time-step frames and
    per-species/level fields (e.g. C13700000, I13100030).

    Returns {"fields": [name,...], "frames": [ {"label": str, "lat": [..],
             "lon": [..], "data": {field: [..]}} , ... ]}.
    Robust to comma- or whitespace-delimited output, with or without a header."""
    with open(path, "r", errors="replace") as f:
        raw = [ln.rstrip("\n") for ln in f if ln.strip()]
    if not raw:
        return {"fields": [], "frames": []}

    # locate a header line containing LAT and LON
    hdr_idx = None
    for k, ln in enumerate(raw[:5]):
        if "lat" in ln.lower() and "lon" in ln.lower():
            hdr_idx = k; break

    def split(ln):
        return [t for t in (ln.split(",") if "," in ln else ln.split()) if t != ""]

    frames = {}      # label -> {"lat":[], "lon":[], "data":{field:[]}}
    order = []
    if hdr_idx is not None:
        cols = [c.strip() for c in split(raw[hdr_idx])]
        low = [c.lower() for c in cols]
        ilat = next(i for i, c in enumerate(low) if c == "lat" or "lat" in c)
        ilon = next(i for i, c in enumerate(low) if c == "lon" or "lon" in c)
        base = max(ilat, ilon)
        field_idx = list(range(base + 1, len(cols)))
        fields = [cols[j] for j in field_idx]
        time_idx = [i for i in range(min(ilat, ilon)) if i not in (ilat, ilon)]
        for ln in raw[hdr_idx + 1:]:
            p = split(ln)
            if len(p) <= base:
                continue
            try:
                la = float(p[ilat]); lo = float(p[ilon])
            except Exception:
                continue
            label = " ".join(p[i] for i in time_idx) if time_idx else "all"
            fr = frames.get(label)
            if fr is None:
                fr = {"lat": [], "lon": [], "data": {f: [] for f in fields}}
                frames[label] = fr; order.append(label)
            fr["lat"].append(la); fr["lon"].append(lo)
            for jj, f in zip(field_idx, fields):
                try:
                    fr["data"][f].append(float(p[jj]))
                except Exception:
                    fr["data"][f].append(0.0)
    else:
        # headerless numeric: assume [date ints ... LAT LON field1 field2 ...]
        first = split(raw[0])
        nums = []
        for t in first:
            try:
                nums.append(float(t))
            except Exception:
                nums.append(None)
        # find lat/lon start
        base = 4 if len(nums) >= 6 else 0
        nfield = max(0, len(nums) - base - 2)
        fields = [f"f{k+1}" for k in range(nfield)]
        for ln in raw:
            p = split(ln)
            try:
                vals = [float(x) for x in p]
            except Exception:
                continue
            if len(vals) < base + 2:
                continue
            la = vals[base]; lo = vals[base + 1]
            label = " ".join(str(int(vals[i])) for i in range(base)) if base else "all"
            fr = frames.get(label)
            if fr is None:
                fr = {"lat": [], "lon": [], "data": {f: [] for f in fields}}
                frames[label] = fr; order.append(label)
            fr["lat"].append(la); fr["lon"].append(lo)
            for k, f in enumerate(fields):
                fr["data"][f].append(vals[base + 2 + k])

    return {"fields": fields, "frames": [dict(label=l, **frames[l]) for l in order]}
