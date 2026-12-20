# -*- coding: utf-8 -*-
"""
weatherDashboardApp.py
======================
App web TEMPATAN: peta domain + timeseries pelbagai lokasi + geostatistik
(termasuk analisis arah angin circular).

Jalankan:  python weatherDashboardApp.py   ->  http://localhost:8000

Bahagian 1 - Peta Interaktif (contourf variable + quiver angin, slider masa)
Bahagian 2 - Timeseries pelbagai lokasi (line / windrose)
Bahagian 3 - Geostatistical Analysis:
   * variable skalar -> statistik deskriptif, trend, korelasi, domain
   * wdir (arah angin) -> statistik CIRCULAR (auto-tarik wspd sekali):
       dominant sector, sector frequency, directional persistence,
       circular mean, resultant length R, transport-alignment index
   * butang Simpan (CSV + PNG) -> folder geostat_output/
"""

import os
import io
import json
import math
import re
import subprocess
import gzip


def _json_safe(o):
    """Recursively replace NaN/Infinity (invalid JSON) with None so the browser
    can parse the response. Also coerces numpy scalars to native types."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(x) for x in o]
    try:
        import numpy as _np
        if isinstance(o, _np.floating):
            v = float(o); return v if math.isfinite(v) else None
        if isinstance(o, _np.integer):
            return int(o)
        if isinstance(o, _np.ndarray):
            return _json_safe(o.tolist())
    except Exception:
        pass
    return o
import base64
import threading
import datetime
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, SymLogNorm

try:
    import eccodes as ec
except Exception as e:
    raise SystemExit("Perlu pakej 'eccodes'. Pasang: pip install eccodes") from e

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except Exception:
    HAS_CARTOPY = False

import geostatAnalysis as GEO
import trajectoryHysplit as TRAJ
import trajectoryCluster as TC
import riskDispersion as RD
import districtAnalysis as DIST

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8000"))
HOST = os.environ.get("HOST", "0.0.0.0")
HTML_FILE = os.path.join(BASE_DIR, "dashboard_app.html")
MANIFEST_FILE = os.path.join(BASE_DIR, "manifest.webmanifest")
SERVICE_WORKER_FILE = os.path.join(BASE_DIR, "mobile-sw.js")
GEO_OUT = os.path.join(BASE_DIR, "geostat_output")
TRAJ_OUT = os.path.join(BASE_DIR, "trajectory_output")
HYSPLIT_WORKING = os.path.join(BASE_DIR, "hysplit4", "working")
HYSPLIT_EXE = os.path.join(BASE_DIR, "hysplit4", "exec", "hyts_std.exe")
HYSPLIT_EXEC = os.path.join(BASE_DIR, "hysplit4", "exec")
HYCS_EXE = os.path.join(HYSPLIT_EXEC, "hycs_std.exe")
CON2ASC_EXE = os.path.join(HYSPLIT_EXEC, "con2asc.exe")
PROFILE_EXE = os.path.join(HYSPLIT_EXEC, "profile.exe")
VMIXING_EXE = os.path.join(HYSPLIT_EXEC, "vmixing.exe")
CON2REM_EXE = os.path.join(HYSPLIT_EXEC, "con2rem.exe")
PAR2ASC_EXE = os.path.join(HYSPLIT_EXEC, "par2asc.exe")
CONDECAY_EXE = os.path.join(HYSPLIT_EXEC, "condecay.exe")
CONCSUM_EXE = os.path.join(HYSPLIT_EXEC, "concsum.exe")
CONMERGE_EXE = os.path.join(HYSPLIT_EXEC, "conmerge.exe")
CONAVGPD_EXE = os.path.join(HYSPLIT_EXEC, "conavgpd.exe")
SETUP_CFG = os.path.join(HYSPLIT_WORKING, "SETUP.CFG")
ACTIVITY_FILE = os.path.join(HYSPLIT_WORKING, "activity_unit.txt")
DOSE_BATCH_FILE = os.path.join(HYSPLIT_WORKING, "run_dose_pipeline.bat")
DISP_OUT = os.path.join(BASE_DIR, "dispersion_output")
ERMS_LAYOUT_DIR = os.path.join(DISP_OUT, "Stored_ERMS_Layouts")
MYS_DISTRICT_SHP = os.path.join(HYSPLIT_WORKING, "gadm41_MYS_shp", "gadm41_MYS_2.shp")
ERMS_FILE = os.path.join(HYSPLIT_WORKING, "ERMS_STATION.xlsx")
POP_FILE = os.path.join(HYSPLIT_WORKING, "population_district.csv")
_ERMS_CACHE = None; _POP_CACHE = None; _DISTRICT_META_CACHE = None
_PWA_ICON_CACHE = {}
ML_TRAJ_OUT = os.path.join(BASE_DIR, "ml_trajectory_output")
_ML_PATH_MODEL_CACHE = {"id": None, "artifact": None}
_ML_PATH_MODEL_LOCK = threading.Lock()
_ML_ERA5_TIMESTAMP_CACHE = {}
_ML_ERA5_WEATHER_CACHE = {}
_ML_PREDICTION_CACHE = {}
_ML_TRAJECTORY_PROGRESS = {}


def pwa_icon_png(size):
    """Generate Android launcher icons from the dashboard's existing visual mark."""
    size = 512 if int(size) >= 512 else 192
    cached = _PWA_ICON_CACHE.get(size)
    if cached:
        return cached
    import matplotlib.patches as patches
    fig = plt.figure(figsize=(1, 1), dpi=size, facecolor="#0f3b54")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.add_patch(patches.Rectangle((0, 0), 100, 100, color="#0f3b54"))
    ax.add_patch(patches.Circle((50, 50), 39, facecolor="#15667f",
                                edgecolor="#e0a94e", linewidth=2.8))
    ax.add_patch(patches.Polygon([[31, 50], [78, 35], [78, 65]], closed=True,
                                 facecolor="#e0a94e", alpha=0.88, edgecolor="none"))
    ax.add_patch(patches.Circle((31, 50), 6.4, facecolor="#e0a94e",
                                edgecolor="#0c2f43", linewidth=1.5))
    ax.add_patch(patches.Circle((31, 50), 2.2, facecolor="#0c2f43", edgecolor="none"))
    for x, y, r in ((72, 45, 1.4), (75, 55, 1.2), (66, 51, 1.0)):
        ax.add_patch(patches.Circle((x, y), r, facecolor="#f4e6cf", edgecolor="none"))
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=size, facecolor="#0f3b54")
    plt.close(fig); data = buf.getvalue(); _PWA_ICON_CACHE[size] = data
    return data


def local_lan_ip():
    """Best-effort IPv4 address for the Android trusted-LAN startup message."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))       # UDP connect selects an interface; sends no packet.
        return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        s.close()


def dose_batch_particle_settings():
    """Read NUMPAR/MAXPAR directly from the standalone dose batch file.

    Full Simulation uses these values as the single source of truth, so its UI,
    SETUP.CFG and run_dose_pipeline.bat cannot silently diverge.
    """
    import re
    result = {"numpar": 1, "maxpar": 300000, "source": "built-in fallback"}
    try:
        with open(DOSE_BATCH_FILE, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        mn = re.search(r"\bnumpar\s*=\s*(\d+)", text, re.I)
        mx = re.search(r"\bmaxpar\s*=\s*(\d+)", text, re.I)
        if mn:
            result["numpar"] = max(int(mn.group(1)), 1)
        if mx:
            result["maxpar"] = max(int(mx.group(1)), result["numpar"])
        result["source"] = os.path.basename(DOSE_BATCH_FILE)
    except OSError as exc:
        result["warning"] = str(exc)
    return result


def update_dose_batch_particle_settings(numpar, maxpar):
    """Persist dashboard particle settings into run_dose_pipeline.bat.

    Only the two ``echo numpar/maxpar`` assignments are changed. The updated
    file is read back and verified before Full Simulation is allowed to run.
    """
    import re
    try:
        numpar = int(numpar); maxpar = int(maxpar)
    except (TypeError, ValueError) as exc:
        raise ValueError("NUMPAR and MAXPAR must be whole numbers.") from exc
    if numpar < 1:
        raise ValueError("NUMPAR must be at least 1.")
    if maxpar < numpar:
        raise ValueError("MAXPAR must be greater than or equal to NUMPAR.")
    with open(DOSE_BATCH_FILE, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    text, n1 = re.subn(r"(?im)^(\s*echo\s+numpar\s*=\s*)\d+(\s*,.*)$",
                       rf"\g<1>{numpar}\g<2>", text, count=1)
    text, n2 = re.subn(r"(?im)^(\s*echo\s+maxpar\s*=\s*)\d+(\s*,.*)$",
                       rf"\g<1>{maxpar}\g<2>", text, count=1)
    if n1 != 1 or n2 != 1:
        raise RuntimeError("Could not locate NUMPAR/MAXPAR assignments in run_dose_pipeline.bat.")
    tmp = DOSE_BATCH_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write(text)
    os.replace(tmp, DOSE_BATCH_FILE)
    saved = dose_batch_particle_settings()
    if saved["numpar"] != numpar or saved["maxpar"] != maxpar:
        raise RuntimeError("Particle settings did not verify after updating the batch file.")
    saved["source"] = "dashboard -> " + os.path.basename(DOSE_BATCH_FILE)
    return saved


def cleanup_hysplit_transients():
    """Delete generated HYSPLIT products from the shared working directory.

    CONTROL/SETUP, meteorological inputs, shapefiles and user-requested KMZ files
    are deliberately preserved. Call this while holding ``_LOCK`` whenever a
    simulation may be running in another request.
    """
    removed = []
    freed = 0
    if not os.path.isdir(HYSPLIT_WORKING):
        return {"count": 0, "bytes": 0, "files": []}
    for ent in os.scandir(HYSPLIT_WORKING):
        if not ent.is_file():
            continue
        name = ent.name
        upper = name.upper()
        lower = name.lower()
        generated = (
            upper.startswith(("TG_", "CG_", "DG_", "SG_", "PARDUMP")) or
            lower.startswith(("cdump", "tdump", "rdump")) or
            upper in {"VMSDIST", "CONC.CFG"}
        )
        if not generated:
            continue
        try:
            size = ent.stat().st_size
            os.remove(ent.path)
            removed.append(name)
            freed += size
        except OSError as exc:
            print(f"[CLEANUP] could not remove {name}: {exc}", flush=True)
    if removed:
        print(f"[CLEANUP] removed {len(removed)} temporary file(s), "
              f"freed {freed / (1024 ** 2):.1f} MB", flush=True)
    return {"count": len(removed), "bytes": freed, "files": removed}


def compact_runtime_memory(reason="heavy API response completed"):
    """Release transient Python/plot memory without deleting usable results.

    The latest result cache for Save/CSV/downstream analysis is deliberately
    retained.  Only old bounded entries, finished progress histories and
    unreferenced objects are removed.  On Windows the process working set is
    then trimmed so released pages become visible as available RAM promptly.
    """
    import gc
    evicted = 0
    limits = {
        "_GEO_CACHE": 3,
        "_OGIMET_CACHE": 4,
        "_ML_ERA5_TIMESTAMP_CACHE": 3,
        "_ML_ERA5_WEATHER_CACHE": 3,
        "_ML_TRAJECTORY_PROGRESS": 3,
        "_DOMAIN_BULK_RI_CACHE": 1,
        "_SOURCE_WEATHER_CACHE": 2,
        "_ENSEMBLE_CACHE": 2,
    }
    with _CACHE_LOCK:
        for name, limit in limits.items():
            cache = globals().get(name)
            if not isinstance(cache, dict):
                continue
            while len(cache) > limit:
                cache.pop(next(iter(cache)), None); evicted += 1
        for name in ("_MULTI_PROGRESS", "_CLUSTER_PROGRESS"):
            cache = globals().get(name)
            if not isinstance(cache, dict) or len(cache) <= 12:
                continue
            # Remove the oldest completed jobs first; never disrupt an active run.
            for key in list(cache):
                if len(cache) <= 12:
                    break
                if cache.get(key, {}).get("done"):
                    cache.pop(key, None); evicted += 1
    try:
        plt.close("all")
    except Exception:
        pass
    collected = int(gc.collect())
    working_set_trimmed = False
    if os.name == "nt":
        try:
            import ctypes
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            working_set_trimmed = bool(ctypes.windll.psapi.EmptyWorkingSet(handle))
            if not working_set_trimmed:
                minus_one = ctypes.c_size_t(-1).value
                working_set_trimmed = bool(
                    ctypes.windll.kernel32.SetProcessWorkingSetSize(
                        handle, minus_one, minus_one))
        except Exception:
            working_set_trimmed = False
    print(f"[RAM] {reason}: evicted={evicted}, gc={collected}, "
          f"working_set_trimmed={working_set_trimmed}", flush=True)
    return {"evicted_cache_entries": evicted, "gc_collected": collected,
            "working_set_trimmed": working_set_trimmed,
            "latest_results_preserved": True}

# Radionuclide presets for the concentration model (HYSPLIT deposition definitions).
# particle = "diameter(um) density(g/cc) shape"; wet = "Henry in-cloud below-cloud";
# halflife in DAYS. Gas species use particle "0.0 0.0 0.0".
RADIONUCLIDES = {
    "Cs-137": {"id": "C137", "particle": "1.0 1.0 1.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
               "wet": "0.0 8.0E-05 8.0E-05", "halflife": "10960.0", "resusp": "0.0"},
    "Cs-134": {"id": "C134", "particle": "1.0 1.0 1.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
               "wet": "0.0 8.0E-05 8.0E-05", "halflife": "752.0", "resusp": "0.0"},
    "I-131":  {"id": "I131", "particle": "0.0 0.0 0.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
               "wet": "1.0E-3 4.0E-05 4.0E-05", "halflife": "8.0", "resusp": "0.0"},
    "I-133":  {"id": "I133", "particle": "0.0 0.0 0.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
               "wet": "1.0E-3 4.0E-05 4.0E-05", "halflife": "0.87", "resusp": "0.0"},
    "Sr-90":  {"id": "SR90", "particle": "1.0 1.0 1.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
               "wet": "0.0 8.0E-05 8.0E-05", "halflife": "10512.0", "resusp": "0.0"},
    "Te-132": {"id": "TE32", "particle": "1.0 1.0 1.0", "drydep": "0.01 0.0 0.0 0.0 0.0",
               "wet": "0.0 8.0E-05 8.0E-05", "halflife": "3.2", "resusp": "0.0"},
    "Xe-133": {"id": "XE33", "particle": "0.0 0.0 0.0", "drydep": "0.0 0.0 0.0 0.0 0.0",
               "wet": "0.0 0.0 0.0", "halflife": "5.24", "resusp": "0.0"},
}

# Dose-conversion factors for con2rem's activity_unit.txt (EDITABLE defaults):
# thalf = half-life (seconds); cloud = cloudshine (mSv/h per Bq/m3);
# ground = groundshine (mSv/h per Bq/m2); inhal = inhalation (mSv/Bq).
# Cs-137 & I-131 defaults are taken from the user's activity_unit.txt.
DOSE_FACTORS = {
    "Cs-137": {"thalf": "9.52093E+08", "cloud": "8.80E-08", "ground": "2.10E-09", "inhal": "4.60E-06"},
    "I-131":  {"thalf": "6.94656E+05", "cloud": "6.05E-08", "ground": "8.75E-10", "inhal": "7.40E-06"},
    "Cs-134": {"thalf": "6.514E+07",   "cloud": "1.60E-07", "ground": "3.80E-09", "inhal": "4.63E-06"},
    "I-133":  {"thalf": "7.488E+04",   "cloud": "9.94E-08", "ground": "2.22E-09", "inhal": "3.90E-06"},
    "Sr-90":  {"thalf": "9.083E+08",   "cloud": "0.00E+00", "ground": "0.00E+00", "inhal": "3.60E-05"},
    "Te-132": {"thalf": "2.768E+05",   "cloud": "3.36E-08", "ground": "7.63E-10", "inhal": "2.40E-06"},
    "Xe-133": {"thalf": "4.530E+05",   "cloud": "5.00E-09", "ground": "0.00E+00", "inhal": "0.00E+00"},
}


def write_activity_unit(nuclides):
    """Build activity_unit.txt (con2rem dose-conversion file) from the user's
    radionuclide list, filling half-life + cloud/ground/inhalation shine factors
    (defaults from DOSE_FACTORS, overridable per nuclide)."""
    # con2rem is an old Fortran program and reads this as fixed-width E11.5.
    # Short values such as ``8.80E-08`` shift the following columns and abort
    # with "forrtl: severe (64): input conversion error".
    hdr = ("Mass Nucl         T1/2       Emit1       Emit2       Emit3       Emit4  "
           "Cloudshine Groundshine Inhalation\n"
           "Hr=   0.00         sec          Bq          Bq          Bq          Bq "
           "mSv/h Bq/m3 mSv/h Bq/m2   mSv/Bq\n")
    rows = []

    def e11(value, default):
        """Return the exact-width scientific field expected by con2rem."""
        raw = value if value not in (None, "") else default
        return f"{float(raw):11.5E}"

    for i, nc in enumerate(nuclides or []):
        nm = nc.get("name"); pre = RADIONUCLIDES.get(nm)
        if not pre:
            continue
        dfd = DOSE_FACTORS.get(nm, {})
        def g(k, d):
            v = nc.get(k)
            return v if v not in (None, "") else dfd.get(k, d)
        rows.append(f"{i+1:04d} {pre['id']:<5s} {e11(g('thalf','1.0E+00'), '1.0E+00')} "
                    f"1.00000E+00 1.00000E+00 1.00000E+00 1.00000E+00 "
                    f"{e11(g('cloud','0.0'), '0.0')} {e11(g('ground','0.0'), '0.0')} "
                    f"{e11(g('inhal','0.0'), '0.0')}")
    if not rows:
        return None
    text = hdr + "\n".join(rows) + "\n"
    with open(ACTIVITY_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text
_DISTRICTS = None
HYSPLIT_CONTROL = os.path.join(HYSPLIT_WORKING, "CONTROL")
DEFAULT_TRAJ = os.path.join(HYSPLIT_WORKING, "default_traj")


def traj_template_path():
    """Template for trajectory runs -> pristine default_traj if present, else CONTROL.
    This keeps trajectory runs independent of the concentration CONTROL written by
    the dispersion model."""
    return DEFAULT_TRAJ if os.path.exists(DEFAULT_TRAJ) else HYSPLIT_CONTROL

# ---- Sumber data met untuk HYSPLIT (Section 4 & 5) ----
MON_ABBR = ["jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec"]
MET_SOURCES = {
    "ERA5": {"dir": "D:/Desktop_D/MetData/ERA5/", "fmt": "era5", "gran": "monthly"},
    "GDAS": {"dir": "D:/Desktop_D/MetData/gdas1/",                "fmt": "gdas1", "gran": "weekly"},
    "NCEP": {"dir": "D:/Desktop_D/MetData/NCEP/",           "fmt": "ncep", "gran": "monthly"},
}


def _gdas_week(day):
    return min(5, (day - 1) // 7 + 1)


def met_files_for(source, lo_dt, hi_dt):
    """Senarai (dir, nama) fail met yang meliputi julat [lo_dt, hi_dt]
    ikut sumber terpilih (ERA5/GDAS/NCEP) dan format failnya."""
    import datetime as dt
    cfg = MET_SOURCES.get(source, MET_SOURCES["ERA5"])
    d = cfg["dir"]; fmt = cfg["fmt"]
    out = []; seen = set()

    def add(fn):
        k = (d, fn)
        if k not in seen:
            seen.add(k); out.append(k)

    if cfg["gran"] == "monthly":
        y, m = lo_dt.year, lo_dt.month
        while (y, m) <= (hi_dt.year, hi_dt.month):
            add(f"ERA{y % 100:02d}{m:02d}" if fmt == "era5" else f"RP{y:04d}{m:02d}.gbl")
            if m == 12:
                y += 1; m = 1
            else:
                m += 1
    else:  # weekly (gdas1)
        cur = dt.datetime(lo_dt.year, lo_dt.month, lo_dt.day)
        end = dt.datetime(hi_dt.year, hi_dt.month, hi_dt.day)
        while cur <= end:
            add(f"gdas1.{MON_ABBR[cur.month - 1]}{cur.year % 100:02d}.w{_gdas_week(cur.day)}")
            cur += dt.timedelta(days=1)
    return out
_TRAJ_CACHE = {}
_CLUSTER_CACHE = {}
CLUSTER_OUT = os.path.join(BASE_DIR, "cluster_output")
RISK_OUT = os.path.join(BASE_DIR, "risk_output")
_RISK_CACHE = {}
_MULTI_CACHE = {}
_MULTI_PROGRESS = {}
_CLUSTER_PROGRESS = {}
_ENSEMBLE_CACHE = {}
_MULTI_SOURCE_RISK = {}  # source-specific RI/scenarios for combined ERMS optimization
_RISK_SOURCES = {}  # processed sources -> generated trajectories (session)
_DISP_CACHE = {}    # last HYSPLIT dispersion frames (session)
_DISPERSION_REACH = {
    # Zero preserves the former relative 0.1%-of-peak criterion. A positive
    # value is an absolute receptor-region air-activity threshold (Bq/m3 when
    # the configured source term is in Bq/h).
    "activity_min": 0.0,
    "legacy_fraction": 1e-3,
}
_DOMAIN_BULK_RI_CACHE = {}  # last two vectorised domain Ri fields
_SOURCE_WEATHER_CACHE = {}  # bounded launch-weather cache for repeated cluster runs
_CACHE_LOCK = threading.Lock()
_CLUSTER_RUN_LOCK = threading.Lock()


def _update_job_progress(cache, progress_id, stage, message, *, stamp=None,
                         status="info", current=None, total=None, done=False):
    """Publish bounded progress plus elapsed/estimated remaining time."""
    if not progress_id:
        return
    now_dt = datetime.datetime.now()
    now = now_dt.strftime("%H:%M:%S")
    event = {"time": now, "stage": str(stage), "message": str(message),
             "status": str(status)}
    if stamp is not None:
        event["date"] = str(stamp)
    if current is not None:
        event["current"] = int(current)
    if total is not None:
        event["total"] = int(total)
    with _CACHE_LOCK:
        state = cache.setdefault(str(progress_id),
                    {"events": [], "done": False, "updated": now,
                     "started_epoch": now_dt.timestamp()})
        state["event_seq"] = int(state.get("event_seq", 0)) + 1
        event["seq"] = state["event_seq"]
        state["events"].append(event)
        # The browser tracks monotonically increasing seq values, so a compact
        # sliding window remains live even after many thousands of files.
        state["events"] = state["events"][-400:]
        state.update({"stage": str(stage), "message": str(message),
                      "status": str(status), "updated": now,
                      "done": bool(done)})
        if current is not None:
            state["current"] = int(current)
        if total is not None:
            state["total"] = int(total)
        elapsed = max(0.0, now_dt.timestamp() - float(state["started_epoch"]))
        state["elapsed_seconds"] = round(elapsed, 1)
        cur = int(state.get("current", 0)); tot = int(state.get("total", 0))
        state["eta_seconds"] = (0.0 if done else
            round(elapsed / cur * (tot - cur), 1)
            if cur > 0 and tot > cur else None)
        # Keep only the latest twenty run logs to avoid an unbounded session cache.
        while len(cache) > 20:
            oldest = next(iter(cache))
            if oldest == str(progress_id) and len(cache) > 1:
                oldest = next(key for key in cache if key != str(progress_id))
            cache.pop(oldest, None)


def update_multi_progress(progress_id, stage, message, **kwargs):
    _update_job_progress(_MULTI_PROGRESS, progress_id, stage, message, **kwargs)


def update_cluster_progress(progress_id, stage, message, **kwargs):
    _update_job_progress(_CLUSTER_PROGRESS, progress_id, stage, message, **kwargs)


def job_progress_snapshot(cache, progress_id, waiting_message):
    """Return live timing values even while a long HYSPLIT subprocess is running."""
    with _CACHE_LOCK:
        state = cache.get(str(progress_id))
        if not state:
            return {"events": [], "done": False, "stage": "waiting",
                    "message": waiting_message, "elapsed_seconds": 0.0,
                    "eta_seconds": None}
        snapshot = {**state, "events": list(state.get("events", []))}
    elapsed = max(0.0, datetime.datetime.now().timestamp() -
                  float(snapshot.get("started_epoch", datetime.datetime.now().timestamp())))
    cur = int(snapshot.get("current", 0)); total = int(snapshot.get("total", 0))
    snapshot["elapsed_seconds"] = round(elapsed, 1)
    snapshot["eta_seconds"] = (0.0 if snapshot.get("done") else
        round(elapsed / cur * (total - cur), 1)
        if cur > 0 and total > cur else None)
    return snapshot


def bounded_cache_get(cache, key):
    """Thread-safe LRU-style read for small in-process analysis caches."""
    with _CACHE_LOCK:
        if key not in cache:
            return None
        value = cache.pop(key)
        cache[key] = value
        return value


def bounded_cache_put(cache, key, value, max_items):
    """Keep only the most recently used entries; return number evicted."""
    evicted = 0
    with _CACHE_LOCK:
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > max(1, int(max_items)):
            cache.pop(next(iter(cache)))
            evicted += 1
    return evicted
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]

# Titik rujukan "Malaysia" untuk transport-alignment index (ubah jika perlu)
MALAYSIA_TARGET = (4.0, 108.0)   # (lat, lon) - central Malaysia
GRIB_LAT_RANGE = (-15.0, 55.0)   # ERA5 domain extent (lat)
GRIB_LON_RANGE = (55.0, 165.0)   # ERA5 domain extent (lon)

STATIONS_FILE = os.path.join(BASE_DIR, "NPPstation.xlsx")
_STATIONS_CACHE = None

# Bounding boxes (lat_min, lat_max, lon_min, lon_max) for receptor countries
COUNTRY_BBOX = {
    "Malaysia": (0.8, 7.4, 99.6, 119.3),
    "Singapore": (1.15, 1.50, 103.6, 104.1),
    "Indonesia": (-11.0, 6.1, 95.0, 141.0),
    "Thailand": (5.6, 20.5, 97.3, 105.7),
    "Vietnam": (8.2, 23.4, 102.1, 109.5),
    "Philippines": (4.6, 21.1, 116.9, 126.6),
    "Brunei": (4.0, 5.1, 114.0, 115.4),
    "Cambodia": (10.4, 14.7, 102.3, 107.6),
    "Laos": (13.9, 22.5, 100.1, 107.7),
    "Myanmar": (9.6, 28.5, 92.2, 101.2),
    "China": (18.2, 45.0, 73.5, 135.0),
    "Japan": (30.0, 45.6, 129.0, 146.0),
    "South Korea": (33.1, 38.6, 125.9, 129.6),
    "Taiwan": (21.9, 25.4, 120.0, 122.0),
    "India": (6.7, 35.5, 68.1, 97.4),
    "Bangladesh": (20.7, 26.6, 88.0, 92.7),
    "Sri Lanka": (5.9, 9.9, 79.6, 81.9),
}

# Ibu kota negara (lat, lon) - rujukan arah "terus" untuk relevansi transport
CAPITALS = {
    "Malaysia": (3.139, 101.687), "Singapore": (1.352, 103.820),
    "Indonesia": (-6.208, 106.846), "Thailand": (13.756, 100.502),
    "Vietnam": (21.028, 105.804), "Philippines": (14.599, 120.984),
    "Brunei": (4.903, 114.939), "Cambodia": (11.562, 104.916),
    "Laos": (17.975, 102.630), "Myanmar": (19.746, 96.115),
    "China": (39.904, 116.407), "Japan": (35.676, 139.650),
    "South Korea": (37.567, 126.978), "Taiwan": (25.033, 121.565),
    "India": (28.614, 77.209), "Bangladesh": (23.811, 90.413),
    "Sri Lanka": (6.927, 79.861),
}


def dispersion_reach_setting():
    """JSON-ready description of the shared receptor-reach criterion."""
    value = max(float(_DISPERSION_REACH.get("activity_min", 0.0)), 0.0)
    return {
        "activity_min": value,
        "unit": "Bq/m3",
        "mode": "absolute_activity" if value > 0 else "legacy_relative",
        "legacy_threshold_pct": float(_DISPERSION_REACH["legacy_fraction"]) * 100.0,
    }


def dispersion_reach_decision(receptor_activity, scenario_peak):
    """Apply one shared reach rule to every dispersion approach."""
    value = max(float(receptor_activity or 0.0), 0.0)
    peak = max(float(scenario_peak or 0.0), 0.0)
    setting = dispersion_reach_setting()
    ratio = value / peak if peak > 0 else 0.0
    if setting["activity_min"] > 0:
        reached = value >= setting["activity_min"]
    else:
        reached = ratio >= float(_DISPERSION_REACH["legacy_fraction"])
    return bool(reached), ratio, setting


def grid_receptor_activity(LON, LAT, values, country, target=None):
    """Maximum grid activity inside a receptor-country box, with point fallback."""
    arr = np.asarray(values, float)
    lon = np.asarray(LON, float); lat = np.asarray(LAT, float)
    valid = np.isfinite(arr) & (arr > 0)
    bbox = COUNTRY_BBOX.get(country)
    if bbox and arr.shape == lon.shape == lat.shape:
        inside = (valid & (lat >= bbox[0]) & (lat <= bbox[1]) &
                  (lon >= bbox[2]) & (lon <= bbox[3]))
        if inside.any():
            return float(np.nanmax(arr[inside]))
    tgt = target or CAPITALS.get(country, MALAYSIA_TARGET)
    return RD.sample_grid(lon, lat, arr, tgt[0], tgt[1])


def load_stations():
    """Baca NPPstation.xlsx -> senarai loji unik {name, lat, lon, country}."""
    global _STATIONS_CACHE
    if _STATIONS_CACHE is not None:
        return _STATIONS_CACHE
    out = []
    # 1) Utamakan npp_stations.json (tidak perlu openpyxl semasa run)
    jf = os.path.join(BASE_DIR, "npp_stations.json")
    if os.path.exists(jf):
        try:
            with open(jf, encoding="utf-8") as f:
                out = json.load(f)
            if out:
                _STATIONS_CACHE = out
                print(f"[+] Memuat {len(out)} stesen NPP dari npp_stations.json")
                return out
        except Exception as e:
            print("Amaran: gagal baca npp_stations.json:", e)
    # 2) Fallback: baca terus dari NPPstation.xlsx (perlu openpyxl)
    try:
        import openpyxl
        wb = openpyxl.load_workbook(STATIONS_FILE, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        seen = set()
        for i, r in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                continue
            try:
                lat = float(r[0]); lon = float(r[1])
            except (TypeError, ValueError):
                continue
            country = (r[2] or "").strip()
            name = (r[3] or "").strip()
            key = (name, round(lat, 3), round(lon, 3))
            if not name or key in seen:
                continue
            seen.add(key)
            out.append({"name": name, "lat": round(lat, 4), "lon": round(lon, 4),
                        "country": country})
        out.sort(key=lambda x: (x["country"], x["name"]))
        try:
            with open(jf, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False)
        except Exception:
            pass
        print(f"[+] Memuat {len(out)} stesen NPP dari NPPstation.xlsx")
    except Exception as e:
        print("Amaran: gagal baca NPPstation.xlsx (pasang openpyxl atau "
              "pastikan npp_stations.json wujud):", e)
    _STATIONS_CACHE = out
    return out


# ---------------------------------------------------------------------------
# Section 6: NPP status (in operation / under construction / shut down)
# Base data: npp_reactors.json (dijana dari NPPstation.xlsx, IAEA PRIS).
# 'Live' totals: cuba ambil dari IAEA PRIS (best-effort) -> fallback ke lokal.
# ---------------------------------------------------------------------------
_REACTORS_CACHE = None
NPP_STATUS_ORDER = ["operational", "construction", "shutdown", "other"]
NPP_STATUS_LABEL = {"operational": "In operation",
                    "construction": "Under construction",
                    "shutdown": "Shut down",
                    "other": "Planned / other"}
NPP_STATUS_COLOR = {"operational": "#2e9e5b",
                    "construction": "#e0a94e",
                    "shutdown": "#7d909b",
                    "other": "#b9c6cf"}


def load_reactors():
    global _REACTORS_CACHE
    if _REACTORS_CACHE is not None:
        return _REACTORS_CACHE
    out = []
    jf = os.path.join(BASE_DIR, "npp_reactors.json")
    if os.path.exists(jf):
        try:
            with open(jf, encoding="utf-8") as fh:
                out = json.load(fh)
        except Exception as e:
            print("Amaran: gagal baca npp_reactors.json:", e)
    _REACTORS_CACHE = out
    print(f"[+] Memuat {len(out)} loji NPP (dengan status) dari npp_reactors.json")
    return out


def npp_summary():
    reac = load_reactors()
    counts = {k: 0 for k in NPP_STATUS_ORDER}
    units = {k: 0 for k in NPP_STATUS_ORDER}
    by_country = {}
    for p in reac:
        st = p.get("status", "other")
        if st not in counts:
            st = "other"
        counts[st] += 1
        units[st] += int(p.get("units", 1))
        c = p.get("country") or "Unknown"
        d = by_country.setdefault(c, {k: 0 for k in NPP_STATUS_ORDER})
        d[st] += 1
    rows = []
    for c, d in by_country.items():
        tot = sum(d.values())
        rows.append({"country": c, "total": tot, **d})
    rows.sort(key=lambda r: (-r["operational"], -r["total"], r["country"]))
    return {"counts": counts, "units": units, "total": len(reac),
            "countries": rows,
            "labels": NPP_STATUS_LABEL, "colors": NPP_STATUS_COLOR,
            "order": NPP_STATUS_ORDER}


def fetch_pris_live(timeout=8):
    """Best-effort: ambil jumlah global dari IAEA PRIS. Pulangkan dict atau None.
    PRIS kerap menyekat/lambat untuk capaian automatik; kegagalan bukan ralat."""
    import re
    urls = ["https://pris.iaea.org/PRIS/WorldStatistics/OperationalReactorsByCountry.aspx",
            "https://pris.iaea.org/PRIS/WorldStatistics/UnderConstructionReactorsByCountry.aspx"]
    try:
        import urllib.request
        got = {}
        keys = ["operational", "construction"]
        for url, key in zip(urls, keys):
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) GoMetStat/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                html = resp.read().decode("utf-8", "replace")
            # cari 'Total' baris jumlah reaktor
            m = re.search(r"Total[^0-9]{0,40}?(\d{2,4})", html, re.I | re.S)
            if m:
                got[key] = int(m.group(1))
        if got:
            got["source"] = "IAEA PRIS (live)"
            got["fetched"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            return got
    except Exception as e:
        print("PRIS live fetch gagal (guna data lokal):", e)
    return None


def plot_npp_map():
    reac = load_reactors()
    fig = plt.figure(figsize=(11.2, 5.8), dpi=110)
    if HAS_CARTOPY:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor="#eef2f5")
        ax.add_feature(cfeature.OCEAN, facecolor="#dbe7ee")
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#9fb2bd")
        ax.add_feature(cfeature.BORDERS, linewidth=0.25, edgecolor="#c2ced6")
        tf = ccrs.PlateCarree()
    else:
        ax = plt.axes()
        ax.set_facecolor("#dbe7ee")
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
        ax.grid(True, color="#c2ced6", lw=0.4)
        tf = None
    for st in NPP_STATUS_ORDER:
        pts = [(p["lon"], p["lat"]) for p in reac if p.get("status", "other") == st]
        if not pts:
            continue
        xs, ys = zip(*pts)
        kw = {"transform": tf} if tf is not None else {}
        ax.scatter(xs, ys, s=26, c=NPP_STATUS_COLOR[st], edgecolors="#243", linewidths=0.3,
                   alpha=0.9, label=f"{NPP_STATUS_LABEL[st]} ({len(pts)})", zorder=5, **kw)
    # tanda Malaysia (receptor utama)
    kw = {"transform": tf} if tf is not None else {}
    ax.scatter([MALAYSIA_TARGET[1]], [MALAYSIA_TARGET[0]], s=120, marker="*",
               c="#15667f", edgecolors="white", linewidths=0.7, zorder=6,
               label="Malaysia (receptor)", **kw)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9, facecolor="white")
    ax.set_title("Global Nuclear Power Plants by Status", fontsize=12, fontweight="bold",
                 color="#152430")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Section 7: Risk ranking & dispersion (uses ERA5 wind + precip at NPP sites)
# ---------------------------------------------------------------------------
def npp_candidates(target, max_km=4500.0, statuses=None):
    """NPPs within max_km of the receptor AND inside the ERA5 domain, with
    distance & bearing precomputed."""
    lo, hi = GRIB_LON_RANGE, GRIB_LAT_RANGE  # (lonmin,lonmax),(latmin,latmax)
    reac = load_reactors()
    out = []
    for p in reac:
        if statuses and p.get("status") not in statuses:
            continue
        if not (lo[0] <= p["lon"] <= lo[1] and hi[0] <= p["lat"] <= hi[1]):
            continue
        d = RD.haversine_km(target[0], target[1], p["lat"], p["lon"])
        if d > max_km:
            continue
        q = dict(p); q["dist_km"] = round(d, 1)
        q["bearing"] = round(RD.bearing_deg(p["lat"], p["lon"], target[0], target[1]), 1)
        out.append(q)
    out.sort(key=lambda x: x["dist_km"])
    return out


def screen_npps(mylist, start_int, end_int, npps, target, tol_deg=45.0):
    """One pass over the 2D GRIB files: gather 10u/10v and tp at every NPP plus
    tp at the receptor. Returns per-NPP wind-toward frequency, mean speed, and a
    corridor precipitation proxy (mm over the period)."""
    need = {"10u", "10v", "tp"}
    U = [dict() for _ in npps]; V = [dict() for _ in npps]
    RN = [0.0 for _ in npps]; rec_rain = [0.0]
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        with open(path, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > end_int:
                    ec.codes_release(gid); break
                if d < start_int:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn not in need:
                    ec.codes_release(gid); continue
                t = ec.codes_get(gid, "validityTime")
                stamp = stamp_label(d, t)
                for i, p in enumerate(npps):
                    val = ec.codes_grib_find_nearest(gid, p["lat"], p["lon"])[0]["value"]
                    if sn == "10u":
                        U[i][stamp] = val
                    elif sn == "10v":
                        V[i][stamp] = val
                    else:
                        RN[i] += max(val, 0.0) * 1000.0  # m -> mm accum
                if sn == "tp":
                    rv = ec.codes_grib_find_nearest(gid, target[0], target[1])[0]["value"]
                    rec_rain[0] += max(rv, 0.0) * 1000.0
                ec.codes_release(gid)
    res = []
    for i, p in enumerate(npps):
        stamps = sorted(set(U[i]) & set(V[i]))
        u = np.array([U[i][s2] for s2 in stamps]); v = np.array([V[i][s2] for s2 in stamps])
        if len(u):
            wspd = np.sqrt(u**2 + v**2)
            wdir = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
            freq, mspd, nobs = RD.toward_frequency(wdir, wspd, p["bearing"], tol_deg)
        else:
            freq, mspd, nobs = 0.0, 0.0, 0
        rain = 0.5 * (RN[i] + rec_rain[0])
        q = dict(p); q["freq"] = round(freq, 4); q["wspd"] = round(mspd, 2)
        q["rain_mm"] = round(rain, 2); q["mw"] = p.get("mw", 0.0); q["nobs"] = nobs
        res.append(q)
    return res


def mean_wind_at(mylist, start_int, end_int, lat, lon):
    """Mean u,v (m/s) and wind-direction std (deg) at a point over the period."""
    us = []; vs = []
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        with open(path, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > end_int:
                    ec.codes_release(gid); break
                if d < start_int:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn == "10u":
                    us.append((ec.codes_get(gid, "validityTime"),
                               ec.codes_grib_find_nearest(gid, lat, lon)[0]["value"]))
                elif sn == "10v":
                    vs.append((ec.codes_get(gid, "validityTime"),
                               ec.codes_grib_find_nearest(gid, lat, lon)[0]["value"]))
                ec.codes_release(gid)
    n = min(len(us), len(vs))
    if n == 0:
        return 0.0, 0.0, 30.0, 0
    u = np.array([x[1] for x in us[:n]]); v = np.array([x[1] for x in vs[:n]])
    um, vm = float(np.mean(u)), float(np.mean(v))
    # circular std of transport direction (for plume angular spread)
    trans = np.radians((270.0 - np.degrees(np.arctan2(v, u))) % 360.0 + 180.0)
    Rlen = np.hypot(np.mean(np.cos(trans)), np.mean(np.sin(trans)))
    std_deg = float(np.degrees(np.sqrt(max(-2.0 * np.log(max(Rlen, 1e-6)), 0.0))))
    return um, vm, min(max(std_deg, 6.0), 60.0), n


def load_erms():
    """Existing radiation-monitoring stations (ERMS_STATION.xlsx) -> [{name,lat,lon}]."""
    global _ERMS_CACHE
    if _ERMS_CACHE is not None:
        return _ERMS_CACHE
    out = []
    if os.path.exists(ERMS_FILE):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(ERMS_FILE, read_only=True, data_only=True)
            ws = wb[wb.sheetnames[0]]
            for i, r in enumerate(ws.iter_rows(values_only=True)):
                if i == 0:
                    continue
                try:
                    out.append({"name": str(r[2]).strip(), "lat": float(r[3]), "lon": float(r[4])})
                except Exception:
                    pass
        except Exception as e:
            print("Amaran: gagal baca ERMS_STATION.xlsx:", e)
    _ERMS_CACHE = out
    print(f"[+] Memuat {len(out)} stesen ERMS")
    return out


def load_population():
    """District population (population_district.csv) -> {district_lower: population}."""
    global _POP_CACHE
    if _POP_CACHE is not None:
        return _POP_CACHE
    import csv
    out = {}
    if os.path.exists(POP_FILE):
        try:
            with open(POP_FILE, "r", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    if (str(row.get("sex", "")).lower() == "both"
                            and str(row.get("age", "")).lower() == "overall"
                            and str(row.get("ethnicity", "")).lower() == "overall"):
                        try:
                            out[str(row["district"]).strip().lower()] = float(row["population_100"])
                        except Exception:
                            pass
        except Exception as e:
            print("Amaran: gagal baca population_district.csv:", e)
    _POP_CACHE = out
    print(f"[+] Memuat populasi untuk {len(out)} district")
    return out


def load_district_metadata():
    """Preset population and classification zone keyed by district name."""
    global _DISTRICT_META_CACHE
    if _DISTRICT_META_CACHE is not None:
        return _DISTRICT_META_CACHE
    import csv
    out = {}
    if os.path.exists(POP_FILE):
        try:
            with open(POP_FILE, "r", errors="replace", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    if (str(row.get("sex", "")).lower() != "both"
                            or str(row.get("age", "")).lower() != "overall"
                            or str(row.get("ethnicity", "")).lower() != "overall"):
                        continue
                    name = " ".join(str(row.get("district", "")).lower().split())
                    if not name:
                        continue
                    try:
                        population = float(row.get("population_100") or 0.0)
                    except (TypeError, ValueError):
                        population = 0.0
                    out[name] = {
                        "district": str(row.get("district", "")).strip(),
                        "state": str(row.get("state", "")).strip(),
                        "population": population,
                        "zone": str(row.get("zone", "")).strip().upper() or "Unassigned",
                    }
        except Exception as exc:
            print("Amaran: gagal baca metadata district/zone:", exc)
    # GADM uses the former name Ledang for the current Tangkak district.
    if "tangkak" in out and "ledang" not in out:
        out["ledang"] = dict(out["tangkak"])
    _DISTRICT_META_CACHE = out
    return out


def district_zone(district_name):
    key = " ".join(str(district_name or "").lower().split())
    return (load_district_metadata().get(key) or {}).get("zone", "Unassigned")


# Restrained, colour-blind-conscious palette used for publication-style
# multi-dispersion charts.  Metric identity and zone identity stay consistent.
ACADEMIC_INK = "#263238"
ACADEMIC_GRID = "#D9E1E5"
ACADEMIC_METRIC_COLOURS = {
    "frequency": "#2F6B7C",   # muted teal
    "dose": "#B5654D",        # muted terracotta
    "population": "#547AA5",  # muted blue
}
ACADEMIC_ZONE_COLOURS = [
    "#264653", "#2A9D8F", "#D4A72C", "#C96B4B",
    "#756BB1", "#6C8EAD", "#8A8A8A", "#A67C52",
]


def build_top_district_rankings(districts, frequencies, max_doses, populations,
                                limit=10):
    """Top affected districts by three independent metrics plus zone shares."""
    n = len(districts)
    freq = [float(frequencies[i] or 0.0) if i < len(frequencies) else 0.0
            for i in range(n)]
    dose = [float(max_doses[i] or 0.0) if i < len(max_doses) else 0.0
            for i in range(n)]
    pop = [float(populations[i] or 0.0) if i < len(populations) else 0.0
           for i in range(n)]
    affected = [i for i in range(n) if freq[i] > 0.0]

    def item(di, value):
        return {"district": districts[di].get("name", ""),
                "state": districts[di].get("state", ""),
                "zone": district_zone(districts[di].get("name")),
                "value": float(value)}

    top_frequency = [item(i, freq[i]) for i in
                     sorted(affected, key=lambda i: (-freq[i], districts[i].get("name", "")))[:limit]]
    top_dose = [item(i, dose[i]) for i in
                sorted((i for i in affected if dose[i] > 0.0),
                       key=lambda i: (-dose[i], districts[i].get("name", "")))[:limit]]
    top_population = [item(i, pop[i]) for i in
                      sorted((i for i in affected if pop[i] > 0.0),
                             key=lambda i: (-pop[i], districts[i].get("name", "")))[:limit]]
    rankings = []
    for rank in range(max(len(top_frequency), len(top_dose), len(top_population), 0)):
        rankings.append({"rank": rank + 1,
                         "frequency": top_frequency[rank] if rank < len(top_frequency) else None,
                         "dose": top_dose[rank] if rank < len(top_dose) else None,
                         "population": top_population[rank] if rank < len(top_population) else None})

    grouped = {}
    for di in affected:
        zone = district_zone(districts[di].get("name"))
        row = grouped.setdefault(zone, {"zone": zone, "frequency_sum": 0.0,
                                        "dose_sum_msv": 0.0, "population": 0.0,
                                        "affected_districts": 0})
        row["frequency_sum"] += freq[di]
        row["dose_sum_msv"] += max(dose[di], 0.0)
        row["population"] += max(pop[di], 0.0)
        row["affected_districts"] += 1
    zone_rows = [grouped[key] for key in sorted(grouped,
                 key=lambda value: (value == "Unassigned", value))]
    share_keys = {"frequency_sum": "frequency_share",
                  "dose_sum_msv": "dose_share",
                  "population": "population_share"}
    for metric, share_key in share_keys.items():
        total = sum(float(row[metric]) for row in zone_rows)
        for row in zone_rows:
            row[share_key] = float(row[metric]) / total if total > 0 else 0.0
    return rankings, zone_rows


def plot_top_district_rankings(rankings):
    """Publication-style horizontal small multiples for the three rankings."""
    if not rankings:
        return None
    specs = [
        ("frequency", "Top 10 by plume-passage frequency", "Frequency (%)",
         ACADEMIC_METRIC_COLOURS["frequency"]),
        ("dose", "Top 10 by maximum cumulative dose", "Maximum dose (mSv)",
         ACADEMIC_METRIC_COLOURS["dose"]),
        ("population", "Top 10 by affected population", "Population (people)",
         ACADEMIC_METRIC_COLOURS["population"]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11.4, 12.8), dpi=130)
    for ax, (key, title, xlabel, colour) in zip(axes, specs):
        entries = [row.get(key) for row in rankings if row.get(key)]
        labels = [f"{entry['district']} ["
                  f"{'Unassigned' if entry['zone'] == 'Unassigned' else 'Zone ' + entry['zone']}]"
                  for entry in entries]
        raw = [float(entry["value"]) for entry in entries]
        values = ([100.0 * value for value in raw] if key == "frequency" else raw)
        bars = ax.barh(np.arange(len(entries)), values, color=colour, alpha=0.9,
                       edgecolor="white", linewidth=0.7)
        ax.set_yticks(np.arange(len(entries)), labels)
        ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_title(title, loc="left",
                                                               fontsize=10.5,
                                                               fontweight="bold",
                                                               color=ACADEMIC_INK)
        ax.grid(axis="x", color=ACADEMIC_GRID, linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        xmax = max(values, default=0.0)
        ax.set_xlim(0, xmax * 1.18 if xmax > 0 else 1.0)
        for bar, value in zip(bars, values):
            if key == "frequency":
                label = f"{value:.1f}%"
            elif key == "population":
                label = f"{value:,.0f}"
            else:
                label = f"{value:.3g}"
            ax.text(bar.get_width() + (xmax * 0.012 if xmax else 0.01),
                    bar.get_y() + bar.get_height() / 2, label,
                    va="center", ha="left", fontsize=8, color=ACADEMIC_INK)
        ax.tick_params(axis="both", labelsize=8)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(ACADEMIC_GRID)
    fig.suptitle("Top affected Malaysian districts", fontsize=13,
                 fontweight="bold", color=ACADEMIC_INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.0)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_zone_metric_distribution(zone_rows):
    """Pie small multiples: shares of affected-district burden by preset zone."""
    if not zone_rows:
        return None
    zones = [str(row["zone"]) for row in zone_rows]
    colour_map = {zone: ACADEMIC_ZONE_COLOURS[i % len(ACADEMIC_ZONE_COLOURS)]
                  for i, zone in enumerate(zones)}
    specs = [
        ("frequency_sum", "Frequency burden by zone"),
        ("dose_sum_msv", "Maximum-dose burden by zone"),
        ("population", "Affected population by zone"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.7), dpi=130)

    def autopct(pct):
        return f"{pct:.1f}%" if pct >= 3.0 else ""

    legend_handles = []
    for ax, (metric, title) in zip(axes, specs):
        rows = [row for row in zone_rows if float(row.get(metric, 0.0) or 0.0) > 0]
        values = [float(row[metric]) for row in rows]
        row_zones = [str(row["zone"]) for row in rows]
        if not values:
            ax.text(0.5, 0.5, "No positive data", ha="center", va="center",
                    color=ACADEMIC_INK); ax.axis("off"); continue
        wedges, _, _ = ax.pie(values, colors=[colour_map[zone] for zone in row_zones],
                              startangle=90, counterclock=False, autopct=autopct,
                              pctdistance=0.72,
                              textprops={"fontsize": 8, "color": ACADEMIC_INK},
                              wedgeprops={"edgecolor": "white", "linewidth": 1.0})
        if not legend_handles:
            legend_handles = list(zip(wedges, row_zones))
        ax.set_title(title, fontsize=10, fontweight="bold", color=ACADEMIC_INK)
        ax.axis("equal")
    if legend_handles:
        handles, labels = zip(*legend_handles)
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
                   frameon=False, fontsize=8, title="Preset classification zone",
                   title_fontsize=8.5)
    fig.suptitle("Distribution across preset zones (affected districts only)",
                 fontsize=12.5, fontweight="bold", color=ACADEMIC_INK)
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight",
                                    facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def build_zone_assessment(districts, frequencies, populations, max_doses=None,
                          mean_doses=None, risk_indices=None, max_deposition=None,
                          max_concentration=None, scenario_reached=None,
                          frequency_denominator=1):
    """Aggregate district results using the preset zone column in the CSV."""
    n = len(districts)
    freq = list(frequencies or [0.0] * n)
    pop = list(populations or [0.0] * n)
    max_doses = list(max_doses or [0.0] * n)
    mean_doses = list(mean_doses or [0.0] * n)
    risk_indices = list(risk_indices or [0.0] * n)
    max_deposition = list(max_deposition or [0.0] * n)
    max_concentration = list(max_concentration or [0.0] * n)
    scenarios = [set(s) for s in (scenario_reached or [])]
    denominator = max(int(frequency_denominator or 1), 1)
    grouped = {}
    for di, district in enumerate(districts):
        zone = district_zone(district.get("name"))
        grouped.setdefault(zone, []).append(di)
    rows = []
    for zone in sorted(grouped, key=lambda z: (z == "Unassigned", z)):
        indices = grouped[zone]
        affected = [i for i in indices if i < len(freq) and float(freq[i] or 0.0) > 0]
        zone_events = (sum(1 for reached in scenarios if any(i in reached for i in indices))
                       if scenarios else (1 if affected else 0))
        positive_max_dose = [float(max_doses[i] or 0.0) for i in affected
                             if i < len(max_doses) and float(max_doses[i] or 0.0) > 0]
        positive_mean_dose = [float(mean_doses[i] or 0.0) for i in affected
                              if i < len(mean_doses) and float(mean_doses[i] or 0.0) > 0]
        district_frequencies = [float(freq[i] or 0.0) for i in indices]
        total_population = sum(float(pop[i] or 0.0) for i in indices if i < len(pop))
        affected_population = sum(float(pop[i] or 0.0) for i in affected if i < len(pop))
        risks = [float(risk_indices[i] or 0.0) for i in affected if i < len(risk_indices)]
        rows.append({
            "zone": zone, "total_districts": len(indices),
            "affected_districts": len(affected),
            "district_coverage": len(affected) / max(len(indices), 1),
            "events_reaching_zone": int(zone_events),
            "frequency_denominator": denominator,
            "passage_frequency": zone_events / denominator,
            "mean_district_frequency": (float(np.mean(district_frequencies))
                                        if district_frequencies else 0.0),
            "std_district_frequency": (float(np.std(district_frequencies))
                                       if district_frequencies else 0.0),
            "total_population": int(round(total_population)),
            "affected_population": int(round(affected_population)),
            "population_coverage": affected_population / total_population if total_population > 0 else 0.0,
            "dose_districts": len(positive_max_dose),
            "max_dose_msv": max(positive_max_dose, default=None),
            "mean_dose_msv": (float(np.mean(positive_mean_dose)) if positive_mean_dose else None),
            "std_dose_msv": (float(np.std(positive_mean_dose)) if positive_mean_dose else None),
            "max_deposition": max((float(max_deposition[i] or 0.0) for i in affected
                                   if i < len(max_deposition)), default=0.0),
            "max_air_concentration": max((float(max_concentration[i] or 0.0) for i in affected
                                          if i < len(max_concentration)), default=0.0),
            "mean_risk_index": float(np.mean(risks)) if risks else 0.0,
            "std_risk_index": float(np.std(risks)) if risks else 0.0,
            "max_risk_index": max(risks, default=0.0),
        })
    return rows


def plot_zone_assessment(rows, title="District impact by preset zone"):
    if not rows:
        return None
    labels = [str(row["zone"]) for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), dpi=120)
    specs = [
        ([100.0 * float(r["passage_frequency"]) for r in rows],
         "Scenario passage frequency", "% of scheduled scenarios",
         ACADEMIC_METRIC_COLOURS["frequency"]),
        ([100.0 * float(r["district_coverage"]) for r in rows],
         "Affected district coverage", "% of districts in zone", "#D4A72C"),
        ([float(r["affected_population"]) for r in rows],
         "Unique affected population", "people",
         ACADEMIC_METRIC_COLOURS["population"]),
    ]
    for ax, (values, heading, ylabel, colour) in zip(axes, specs):
        bars = ax.bar(x, values, color=colour, alpha=0.88)
        ax.set_xticks(x, labels); ax.set_xlabel("Preset classification zone")
        ax.set_ylabel(ylabel); ax.set_title(heading, fontsize=10, fontweight="bold")
        ax.grid(axis="y", color=ACADEMIC_GRID, linewidth=0.6)
        for bar, value in zip(bars, values):
            text = f"{value:.1f}%" if ylabel.startswith("%") else f"{value:,.0f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), text,
                    ha="center", va="bottom", fontsize=7)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle(title, fontsize=12, fontweight="bold", color=ACADEMIC_INK)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def load_districts():
    global _DISTRICTS
    if _DISTRICTS is not None:
        return _DISTRICTS
    _DISTRICTS = []
    if os.path.exists(MYS_DISTRICT_SHP):
        try:
            _DISTRICTS = DIST.read_districts(MYS_DISTRICT_SHP)
            print(f"[+] Memuat {len(_DISTRICTS)} district Malaysia dari shapefile GADM")
        except Exception as e:
            print("Amaran: gagal baca shapefile district:", e)
    else:
        print("Amaran: shapefile district tidak dijumpai:", MYS_DISTRICT_SHP)
    return _DISTRICTS


def _species_fields(fields, species):
    sp = species.upper(); depf = None; concf = []
    for fn in fields:
        if not fn.upper().startswith(sp):
            continue
        if fn[-5:] == "00000":
            depf = fn
        else:
            concf.append(fn)
    return depf, concf


def aggregate_species(frames, fields, species):
    """Per grid point, take the max over all time steps of the ground-deposition
    (level 0) and the air-concentration (max over levels > 0) for one species."""
    depf, concf = _species_fields(fields, species)
    acc = {}
    for fr in frames:
        lat = fr["lat"]; lon = fr["lon"]; data = fr["data"]
        dv = data.get(depf) if depf else None
        cvs = [data[c] for c in concf if c in data]
        for i in range(len(lat)):
            key = (round(lat[i], 4), round(lon[i], 4))
            di = dv[i] if dv is not None else 0.0
            ci = max((cv[i] for cv in cvs), default=0.0)
            a = acc.get(key)
            if a is None:
                acc[key] = [di, ci]
            else:
                if di > a[0]:
                    a[0] = di
                if ci > a[1]:
                    a[1] = ci
    lats = []; lons = []; dep = []; conc = []
    for (la, lo), (d, c) in acc.items():
        lats.append(la); lons.append(lo); dep.append(d); conc.append(c)
    return lats, lons, dep, conc, depf, concf


def pretty_time_label(label):
    """Turn a con2asc time key like '23 4 15 12 0' into '2023-04-15 12:00 UTC'."""
    toks = str(label).split()
    ints = []
    for t in toks:
        try:
            ints.append(int(t))
        except Exception:
            pass
    if len(ints) >= 4:
        yr, mo, da, hr = ints[0], ints[1], ints[2], ints[3]
        mn = ints[4] if len(ints) >= 5 else 0
        if yr < 100:
            yr += 2000
        return f"{yr:04d}-{mo:02d}-{da:02d} {hr:02d}:{mn:02d} UTC"
    return str(label)


def write_setup_cfg(numpar=10, maxpar=300000, particle_output=False,
                    ninit=1, ndump=24, ncycl=3):
    """Write the HYSPLIT SETUP.CFG namelist (read by hycs_std) controlling the
    particle count and, optionally, particle-position input/output (PARDUMP)."""
    L = ["&SETUP",
         f"numpar = {int(numpar)},",
         f"maxpar = {int(maxpar)},",
         f"ninit = {int(ninit)},",
         f"ndump = {int(ndump)},",
         f"ncycl = {int(ncycl)},"]
    if particle_output:
        L += ["pinpf = 'PARINIT',", "poutf = 'PARDUMP',"]
    L += ["/"]
    text = "\n".join(L) + "\n"
    with open(SETUP_CFG, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def parse_pardump_txt(text):
    """Tolerant parse of par2asc output -> particle positions {lat, lon, hgt}.
    Finds a latitude (-90..90) immediately followed by a longitude (-180..360);
    the next numeric token is treated as the height (m)."""
    parts = []
    for ln in text.splitlines():
        toks = ln.split()
        vals = []
        for t in toks:
            try:
                vals.append(float(t))
            except ValueError:
                vals.append(None)
        nums = [v for v in vals if v is not None]
        if len(nums) < 3:
            continue
        for k in range(len(nums) - 2):
            a, b, c = nums[k], nums[k + 1], nums[k + 2]
            if -90 <= a <= 90 and -180 <= b <= 360 and a != int(a) and b != int(b) \
                    and 0 <= c <= 40000:
                parts.append({"lat": a, "lon": b, "hgt": c})
                break
    return parts


def run_par2asc():
    """Convert PARDUMP -> PARDUMP.txt via par2asc.exe and parse particle positions.
    Windows-only; best-effort."""
    import subprocess
    if not os.path.exists(PAR2ASC_EXE):
        return {"error": "par2asc.exe not found in hysplit4/exec."}
    pardump = os.path.join(HYSPLIT_WORKING, "PARDUMP")
    if not os.path.exists(pardump):
        return {"error": "No PARDUMP file (enable particle output)."}
    outp = os.path.join(HYSPLIT_WORKING, "PARDUMP.txt")
    try:
        if os.path.exists(outp):
            os.remove(outp)
    except Exception:
        pass
    args = [PAR2ASC_EXE, "-iPARDUMP", "-oPARDUMP.txt"]
    try:
        proc = subprocess.run(args, cwd=HYSPLIT_WORKING, timeout=300,
                              capture_output=True, text=True)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as e:
        return {"error": f"par2asc could not run (Windows-only): {e}"}
    if not os.path.exists(outp):
        return {"error": "par2asc produced no PARDUMP.txt.", "log": log[-1000:]}
    with open(outp, "r", errors="replace") as fh:
        raw = fh.read()
    return {"ok": True, "particles": parse_pardump_txt(raw), "raw": raw[:4000]}


def _ascii_spans_calendar_year(path):
    """Return True when a con2asc table contains records from >1 year."""
    years = set()
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                token = line.split(",", 1)[0].strip().split()
                if not token:
                    continue
                try:
                    year = int(float(token[0]))
                except (TypeError, ValueError):
                    continue
                if 0 <= year < 100:
                    year += 2000 if year <= 68 else 1900
                years.add(year)
                if len(years) > 1:
                    return True
    except OSError:
        return False
    return False


def _activity_unit_dose_factors(path):
    """Read the factors actually supplied to con2rem, keyed by pollutant ID."""
    factors = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 10 or not parts[0].isdigit():
                    continue
                try:
                    factors[parts[1].upper()] = {
                        "cloud": float(parts[7]), "ground": float(parts[8]),
                        "inhal": float(parts[9])}
                except (TypeError, ValueError, OverflowError):
                    continue
    except OSError:
        pass
    return factors


def _cross_year_dose_from_ascii(cdump_txt, out_txt, dose_type, breathing=0.925):
    """Convert a cross-year CDUMP without con2rem's year-rollover arithmetic.

    The input CDUMP already contains the configured source term, radioactive
    decay and deposition.  This applies the same activity_unit cloudshine,
    groundshine and inhalation coefficients used by con2rem.  Values are kept
    in con2rem's pre-display units because the common reader below performs the
    established REM-to-mSv x10 conversion.
    """
    import math
    parsed = TRAJ.parse_con2asc_frames(cdump_txt)
    fields = list(parsed.get("fields") or [])
    frames = list(parsed.get("frames") or [])
    factors = _activity_unit_dose_factors(ACTIVITY_FILE)
    if not fields or not frames:
        return {"error": "Cross-year CDUMP ASCII contains no dose-convertible frames."}

    field_factors = {}
    for field in fields:
        text = str(field).upper()
        pollutant = text[:4]
        coeff = factors.get(pollutant)
        if not coeff:
            continue
        ground = text.endswith("00000")
        field_factors[field] = (coeff["ground"] if ground else
                                coeff["cloud"] + float(breathing) * coeff["inhal"])
    if not field_factors:
        return {"error": "No CDUMP pollutant IDs matched activity_unit.txt."}

    frame_times = [_dose_frame_utc(fr.get("label")) for fr in frames]
    gaps = [(b - a).total_seconds() / 3600.0 for a, b in zip(frame_times, frame_times[1:])
            if a is not None and b is not None and b > a]
    default_interval_h = float(np.median(gaps)) if gaps else 1.0
    converted = []
    for index, fr in enumerate(frames):
        data = {}
        if int(dose_type) == 1:
            if index > 0 and frame_times[index] and frame_times[index - 1]:
                interval_h = max((frame_times[index] - frame_times[index - 1]).total_seconds()
                                 / 3600.0, 0.0)
            else:
                interval_h = default_interval_h
        else:
            interval_h = 1.0
        for field in fields:
            factor = field_factors.get(field, 0.0) * interval_h
            values = fr.get("data", {}).get(field, [])
            data[field] = [max(float(value), 0.0) * factor
                           if math.isfinite(float(value)) else 0.0 for value in values]
        converted.append({"label": fr.get("label", ""),
                          "lat": list(fr.get("lat", [])),
                          "lon": list(fr.get("lon", [])), "data": data})

    # Preserve the established archive format used by the on-demand district
    # rate plot.  Writing here also makes the workaround auditable.
    with open(out_txt, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Dose conversion: native cross-year activity_unit conversion\n")
        fh.write("YEAR  MO  DA  HR    LAT     LON " + " ".join(fields) + "\n")
        for fr in converted:
            stamp = _dose_frame_utc(fr.get("label"))
            if stamp is None:
                continue
            for row, (lat, lon) in enumerate(zip(fr["lat"], fr["lon"])):
                values = [fr["data"].get(field, [0.0] * len(fr["lat"]))[row]
                          for field in fields]
                fh.write(f"{stamp.year:4d}  {stamp.month:2d}  {stamp.day:2d}  "
                         f"{stamp.hour:2d}  {float(lat):7.2f}  {float(lon):7.2f} " +
                         " ".join(f"{value:9.2E}" for value in values) + "\n")
    return {"fields": fields, "frames": converted,
            "conversion": "native cross-year activity_unit conversion"}


def run_con2rem_dose(dose_type, out_name):
    """con2rem: cdump -> effective dose. dose_type 0=rate (R/hr), 1=summed per
    averaging period (R). Output is REM; multiply by 10 to report mSv.
    Aggregates per grid point: rate -> peak over time; cumulative -> sum over time.
    Windows-only; best-effort. Returns (lats, lons, vals_mSv) or {'error':...}."""
    import subprocess
    if not os.path.exists(CON2REM_EXE):
        return {"error": "con2rem.exe not found in hysplit4/exec."}
    cdump = os.path.join(HYSPLIT_WORKING, "cdump")
    if not os.path.exists(cdump) or os.path.getsize(cdump) == 0:
        return {"error": "No cdump — run the HYSPLIT concentration first."}
    if not os.path.exists(ACTIVITY_FILE):
        return {"error": "activity_unit.txt not found in hysplit4/working."}
    outp = os.path.join(HYSPLIT_WORKING, out_name)
    for p in (outp, outp + ".txt"):
        if os.path.exists(p):
            try: os.remove(p)
            except Exception: pass
    cdump_txt = cdump + ".txt"
    parsed = None
    # The distributed Windows con2rem build overflows internally when the
    # concentration record changes calendar year.  It can return finite-looking
    # extreme values or Inf even with -t0.  For only those runs, use the exact
    # activity_unit factors directly on the already-decayed CDUMP fields.
    if os.path.isfile(cdump_txt) and _ascii_spans_calendar_year(cdump_txt):
        parsed = _cross_year_dose_from_ascii(cdump_txt, outp + ".txt", dose_type)
        if parsed.get("error"):
            return parsed

    # ``cdump`` is generated with one HYSPLIT pollutant per radionuclide and
    # with the radionuclide half-life already specified in CONTROL.  Therefore
    # decay has already been applied by HYSPLIT.  NOAA's con2rem guidance for
    # this configuration is species matching (-s1) with no second decay
    # calculation (-t0).  The old -t1/default-species path could interpret the
    # elapsed time incorrectly when a run crossed 31 December and inflate the
    # dose by many orders of magnitude, although activity/deposition remained
    # correct.
    if parsed is None:
        args = [CON2REM_EXE, "-icdump", "-aactivity_unit.txt",
                f"-d{int(dose_type)}", "-s1", "-t0", "-e1", "-b0.925",
                f"-o{out_name}"]
        try:
            proc = subprocess.run(args, cwd=HYSPLIT_WORKING, timeout=600,
                                  capture_output=True, text=True)
            log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except Exception as e:
            return {"error": f"con2rem could not run (Windows-only): {e}", "cmd": " ".join(args)}
        if not os.path.exists(outp):
            return {"error": "con2rem produced no output.", "log": log[-1200:], "cmd": " ".join(args)}
        ok2, txt_path, log2 = TRAJ.run_con2asc(HYSPLIT_WORKING, CON2ASC_EXE, out_name)
        if not ok2 or not txt_path:
            return {"error": "con2asc failed on the dose file.", "log": (log + "\n" + (log2 or ""))[-1200:]}
        parsed = TRAJ.parse_con2asc_frames(txt_path)
        parsed["conversion"] = "con2rem -s1 -t0"
    frames = parsed["frames"]; fields = parsed["fields"]
    if not frames or not fields:
        return {"error": "Dose ASCII parsed to zero frames."}
    # per-frame per-point total effective dose in mSv (REM x 10)
    out_frames = []
    nonfinite_values = 0
    for fr in frames:
        la = fr["lat"]; lo = fr["lon"]; data = fr["data"]
        tot = []
        for i in range(len(la)):
            t = 0.0
            for fld in fields:
                vv = data.get(fld)
                if vv is not None:
                    value = float(vv[i])
                    if np.isfinite(value):
                        t += max(value, 0.0)
                    else:
                        nonfinite_values += 1
            tot.append(t * 10.0)
        out_frames.append({"lat": la, "lon": lo, "total": tot, "label": fr["label"]})
    if nonfinite_values:
        return {"error": (f"Dose conversion produced {nonfinite_values} non-finite values; "
                          "the result was rejected instead of entering Multi-Dispersion."),
                "conversion": parsed.get("conversion")}
    return {"ok": True, "frames": out_frames,
            "labels": [pretty_time_label(fr["label"]) for fr in frames],
            "n_frames": len(frames), "ascii": os.path.basename(outp + ".txt"),
            "conversion": parsed.get("conversion", "con2rem -s1 -t0")}


def con2rem_dose_points(dose_type, out_name):
    """Aggregate con2rem dose frames to one value per grid point:
    rate (dose_type 0) -> peak over time; cumulative (1) -> sum over time. mSv."""
    fr = run_con2rem_dose(dose_type, out_name)
    if not fr.get("ok"):
        return fr
    acc = {}
    for f in fr["frames"]:
        for i in range(len(f["lat"])):
            key = (round(f["lat"][i], 4), round(f["lon"][i], 4))
            v = f["total"][i]; cur = acc.get(key)
            if int(dose_type) == 0:
                if cur is None or v > cur[2]:
                    acc[key] = (f["lat"][i], f["lon"][i], v)
            else:
                acc[key] = (f["lat"][i], f["lon"][i], (cur[2] + v) if cur else v)
    flat = list(acc.values())
    return {"ok": True, "lats": [x[0] for x in flat], "lons": [x[1] for x in flat],
            "vals": [x[2] for x in flat], "n_frames": fr["n_frames"]}


def _dose_frame_utc(label):
    """Parse a con2asc YEAR MO DA HR frame label as UTC."""
    import datetime as dt
    try:
        parts = [int(float(x)) for x in str(label).split()[:4]]
        if len(parts) != 4:
            return None
        # Some con2asc builds emit a two-digit year.  Expanding it here keeps
        # sorting and elapsed-time calculations correct across New Year.
        if 0 <= parts[0] < 100:
            parts[0] += 2000 if parts[0] <= 68 else 1900
        return dt.datetime(*parts)
    except (TypeError, ValueError, OverflowError):
        return None


def dg_cumulative_district_max(districts, interval_h, out_name="DG_MULTI", bbox=None,
                               include_grid=False):
    """Integrate DG dose-rate frames and return each district's maximum grid dose.

    DG is produced by ``con2rem -d0`` in mSv/h. For each HYSPLIT grid point,
    cumulative effective dose is sum(DG rate * output interval); each point is
    then assigned to its exact GADM level-2 polygon.
    """
    dg = run_con2rem_dose(0, out_name)
    if not dg.get("ok"):
        return dg
    dt_h = max(float(interval_h), 0.0)
    acc = {}
    for fr in dg.get("frames", []):
        for i, (la, lo) in enumerate(zip(fr["lat"], fr["lon"])):
            key = (round(float(la), 4), round(float(lo), 4))
            cur = acc.get(key)
            val = max(float(fr["total"][i]), 0.0) * dt_h
            if cur is None:
                acc[key] = [float(la), float(lo), val]
            else:
                cur[2] += val
    pts = list(acc.values())
    if not pts:
        return {"error": "DG contained no dose-rate grid points."}
    out = {}
    if districts:
        idx = DIST.assign_points([p[0] for p in pts], [p[1] for p in pts], districts)
        for p, di in zip(pts, idx):
            if di >= 0:
                out[di] = max(out.get(di, 0.0), p[2])
    receptor_max = None
    if bbox:
        receptor_vals = [p[2] for p in pts
                         if bbox[0] <= p[0] <= bbox[1] and bbox[2] <= p[1] <= bbox[3]]
        receptor_max = max(receptor_vals, default=0.0)
    frame_times = [_dose_frame_utc(fr.get("label")) for fr in dg.get("frames", [])]
    frame_times = [stamp for stamp in frame_times if stamp is not None]
    conversion = dg.get("conversion", "con2rem -s1 -t0")
    result = {"ok": True, "district_max": out, "n_frames": dg.get("n_frames", 0),
            "global_max": max((p[2] for p in pts), default=0.0),
            "receptor_max": receptor_max,
            "rate_ascii": dg.get("ascii"),
            "end_utc": max(frame_times) if frame_times else None,
            "conversion": conversion,
            "method": f"sum(DG_mSv_per_h * output_interval_h); {conversion}"}
    if include_grid:
        result["cumulative_grid"] = pts
    return result


def write_cumulative_dose_txt(path, npp_name, start_dt, interval_h,
                              accident_period_h, grid, record_dt=None,
                              conversion_method=None):
    """Write integrated DG dose stamped at the end of the accident period."""
    import datetime as dt
    configured_period_h = abs(float(accident_period_h))
    configured_end = start_dt + dt.timedelta(hours=configured_period_h)
    # Use the actual final DG frame whenever available.
    record_dt = record_dt if isinstance(record_dt, dt.datetime) else configured_end
    period_h = max(0.0, (record_dt - start_dt).total_seconds() / 3600.0)
    if period_h % 24.0 == 0:
        period_label = f"{period_h / 24.0:g} days"
    else:
        period_label = f"{period_h:g} hours ({period_h / 24.0:g} days)"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Cumulative effective dose integrated from DG rate frames\n")
        fh.write(f"# NPP: {npp_name}\n# Start UTC: {start_dt:%Y-%m-%d %H:%M}\n")
        fh.write(f"# Output interval (h): {float(interval_h):g}\n")
        fh.write(f"# Period accident : {period_label}\n")
        if conversion_method:
            fh.write(f"# Dose conversion: {conversion_method}\n")
        fh.write("# Formula: cumulative_mSv = sum(DG_mSv_per_h * interval_h)\n\n")
        fh.write("YEAR  MO  DA  HR    LAT     LON  DOSE\n")
        for lat, lon, dose in grid:
            fh.write(f"{record_dt.year:4d}  {record_dt.month:02d}  {record_dt.day:02d}  "
                     f"{record_dt.hour:02d}  {lat:7.3f}  {lon:8.3f}  {dose:12.5E}\n")


def _verified_cross_year_dose_archive(path):
    """True only for archives written by the rollover-safe conversion path."""
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for _ in range(12):
                line = fh.readline()
                if not line:
                    break
                if (line.lower().startswith("# dose conversion:") and
                        "cross-year" in line.lower()):
                    return True
    except OSError:
        return False
    return False


def con2rem_district_stats(districts):
    """Per-district effective dose for ALL districts: mean CUMULATIVE dose (mSv) and
    time-AVERAGE dose RATE (mSv/h). Windows-only; best-effort. Returns {di: {...}}."""
    rate = run_con2rem_dose(0, "rdump_rate")          # frames of mSv/h
    cum = con2rem_dose_points(1, "rdump_cum")         # per-point cumulative mSv
    stats = {}
    if rate.get("ok") and rate.get("frames"):
        nfr = max(len(rate["frames"]), 1)
        per_frame = {}
        for fr in rate["frames"]:
            idx = DIST.assign_points(fr["lat"], fr["lon"], districts)
            agg = {}
            for i, di in enumerate(idx):
                if di >= 0:
                    agg.setdefault(di, []).append(fr["total"][i])
            for di, vals in agg.items():
                per_frame.setdefault(di, []).append(sum(vals) / len(vals))
        for di, means in per_frame.items():
            stats.setdefault(di, {})["avg_rate"] = sum(means) / nfr
    if cum.get("ok"):
        cidx = DIST.assign_points(cum["lats"], cum["lons"], districts)
        cagg = {}
        for i, di in enumerate(cidx):
            if di >= 0:
                cagg.setdefault(di, []).append(cum["vals"][i])
        for di, vals in cagg.items():
            stats.setdefault(di, {})["cum"] = sum(vals) / len(vals)
    if not stats:
        return {"error": rate.get("error") or cum.get("error") or "No dose computed."}
    return {"ok": True, "stats": stats}


def con2rem_district_dose(districts, start_ymd, hour):
    """Per-district effective-dose-RATE time series (mSv/h) + top-5 ranking and
    per-district mean CUMULATIVE dose (mSv). Windows-only; best-effort."""
    import datetime as dt
    rate = run_con2rem_dose(0, "rdump_rate")          # frames of mSv/h
    if not rate.get("ok"):
        return rate
    cum = con2rem_dose_points(1, "rdump_cum")         # per-point cumulative mSv
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        s_dt = None
    frames = rate["frames"]
    days = []; dist_ts = {}
    for fi, fr in enumerate(frames):
        toks = [int(x) for x in str(fr["label"]).split() if x.strip().lstrip("-").isdigit()]
        if s_dt and len(toks) >= 4:
            yy, mo, da, hr = toks[0], toks[1], toks[2], toks[3]
            if yy < 100:
                yy += 2000
            try:
                fdt = dt.datetime(yy, mo, da, hr)
                days.append((fdt - s_dt).total_seconds() / 86400.0)
            except ValueError:
                days.append(fi * 0.125)
        else:
            days.append(fi * 0.125)
        idx = DIST.assign_points(fr["lat"], fr["lon"], districts)
        tot = fr["total"]; agg = {}
        for i, di in enumerate(idx):
            if di >= 0:
                agg.setdefault(di, []).append(tot[i])
        for di, vals in agg.items():
            dist_ts.setdefault(di, {})[fi] = sum(vals) / len(vals)
    cum_by = {}
    if cum.get("ok"):
        cidx = DIST.assign_points(cum["lats"], cum["lons"], districts)
        cagg = {}
        for i, di in enumerate(cidx):
            if di >= 0:
                cagg.setdefault(di, []).append(cum["vals"][i])
        cum_by = {di: sum(v) / len(v) for di, v in cagg.items()}
    peak = {di: max(v.values()) for di, v in dist_ts.items() if v}
    if not peak:
        return {"error": "Plume did not reach any Malaysian district (no dose)."}
    top = sorted(peak, key=lambda d: -peak[d])[:5]
    nfr = len(days)
    series = {districts[di]["name"]: [dist_ts[di].get(i, 0.0) for i in range(nfr)] for di in top}
    return {"ok": True, "days": days, "series": series,
            "top_idx": top, "top_names": [districts[di]["name"] for di in top],
            "cum_by_idx": cum_by,
            "cum_by_name": {districts[di]["name"]: cum_by.get(di, 0.0) for di in top}}


DOSE_OUT = os.path.join(BASE_DIR, "dose_output")
_DOSE_CACHE = {}


def write_terada_emission(s_dt, cs137, i131):
    """One-row (constant) time-varying source term for condecay's +e flag.
    Header + a single release row keeps it simple (constant along the release)."""
    path = os.path.join(HYSPLIT_WORKING, "TeradaEmission.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("YYYY MM DD HH Cs-137 I-131p\n")
        fh.write(f"{s_dt.year} {s_dt.month:02d} {s_dt.day:02d} {s_dt.hour:02d} "
                 f"{cs137:.3E} {i131:.3E}\n")
    return path


def write_dose_control(src_lat, src_lon, s_dt, run_hours, met_files, tg_name):
    """Concentration CONTROL for the dose pipeline: 2 species (C137,I131) at unit rate
    (the real Bq comes from condecay+TeradaEmission), 4 levels, 3-h sampling, matching
    the proven .bat deposition parameters."""
    y, mo, d, h = s_dt.year, s_dt.month, s_dt.day, s_dt.hour
    L = [f"{y} {mo:02d} {d:02d} {h:02d}", "1",
         f"{src_lat:.2f} {src_lon:.2f} 20.00", f"{int(run_hours)}", "0", "10000.0",
         f"{len(met_files)}"]
    for (mdir, mfile) in met_files:
        L.append(mdir if mdir.endswith(("/", "\\")) else mdir + "/")
        L.append(mfile)
    L += ["2",
          "C137", "1.0", f"{int(run_hours)}", f"{y} {mo:02d} {d:02d} {h:02d} 00",
          "I131", "1.0", f"{int(run_hours)}", f"{y} {mo:02d} {d:02d} {h:02d} 00",
          "1", "0.00 0.00", "0.05 0.05", "90.0 90.0", "./", tg_name,
          "4", "0 10 20 30", "00 00 00 00 00", "00 00 00 00 00", "00 03 00",
          "2",
          "1.0 1.0 1.0", "0.01 0.0 0.0 0.0 0.0", "0.0 8.0E-05 8.0E-05", "10960.0", "0.0",
          "0.0 0.0 0.0", "0.01 0.0 0.0 0.0 0.0", "1.0E-3 4.0E-05 4.0E-05", "8.0", "0.0"]
    text = "\n".join(L) + "\n"
    with open(HYSPLIT_CONTROL, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def _aggregate_dose_parsed(parsed, agg):
    """Aggregate already-parsed con2asc dose frames at each grid coordinate.

    ``mean`` divides by every DG time frame, including frames where a sparse
    point is absent (zero dose), rather than only its non-zero appearances.
    """
    frames = parsed["frames"]; fields = parsed["fields"]
    acc = {}                                  # key -> [lat, lon, val, count]
    for fr in frames:
        for i in range(len(fr["lat"])):
            t = 0.0
            for fld in fields:
                vv = fr["data"].get(fld)
                if vv is not None:
                    t += max(vv[i], 0.0)
            t *= 10.0
            key = (round(fr["lat"][i], 3), round(fr["lon"][i], 3))
            cur = acc.get(key)
            if cur is None:
                acc[key] = [fr["lat"][i], fr["lon"][i], t, 1]
            else:
                cur[3] += 1
                if agg in ("sum", "mean"):
                    cur[2] += t
                else:
                    cur[2] = max(cur[2], t)
    if agg == "mean":
        n_frames = max(len(frames), 1)
        for k in acc:
            acc[k][2] = acc[k][2] / n_frames
    return acc


def _parse_dose_ascii(txt_path, agg):
    """Parse con2asc dose ASCII and aggregate it to grid points in mSv/mSv h-1."""
    return _aggregate_dose_parsed(TRAJ.parse_con2asc_frames(txt_path), agg)


def _district_dose_from_parsed(dg_parsed, sg_parsed, districts):
    """Assign every DG/SG point to its exact GADM L2 polygon.

    Per district, SG is the maximum cumulative grid dose; DG peak is the
    maximum rate across space/time; DG average is the time mean of the maximum
    district rate in every DG frame, with missing sparse frames counted as 0.
    """
    coord_di = {}

    def assigned(fr):
        keys = [(round(float(la), 5), round(float(lo), 5))
                for la, lo in zip(fr["lat"], fr["lon"])]
        missing = list(dict.fromkeys(k for k in keys if k not in coord_di))
        if missing:
            idx = DIST.assign_points([k[0] for k in missing],
                                     [k[1] for k in missing], districts)
            coord_di.update({k: int(di) for k, di in zip(missing, idx)})
        return [coord_di[k] for k in keys]

    def totals(fr, fields):
        out = []
        for i in range(len(fr["lat"])):
            value = 0.0
            for fld in fields:
                vals = fr["data"].get(fld)
                if vals is not None:
                    value += max(float(vals[i]), 0.0)
            out.append(value * 10.0)          # con2rem REM -> mSv
        return out

    cumulative = {}
    for fr in sg_parsed.get("frames", []):
        for di, value in zip(assigned(fr), totals(fr, sg_parsed.get("fields", []))):
            if di >= 0 and value > cumulative.get(di, 0.0):
                cumulative[di] = value

    peak = {}; rate_sum = {}
    dg_frames = dg_parsed.get("frames", [])
    for fr in dg_frames:
        frame_max = {}
        for di, value in zip(assigned(fr), totals(fr, dg_parsed.get("fields", []))):
            if di >= 0 and value > frame_max.get(di, 0.0):
                frame_max[di] = value
        for di, value in frame_max.items():
            peak[di] = max(peak.get(di, 0.0), value)
            rate_sum[di] = rate_sum.get(di, 0.0) + value

    n_frames = max(len(dg_frames), 1)
    all_di = set(cumulative) | set(peak)
    return {di: {"cum_mSv": cumulative.get(di, 0.0),
                 "rate_mSvh": peak.get(di, 0.0),
                 "rate_mean_mSvh": rate_sum.get(di, 0.0) / n_frames}
            for di in all_di}


def _aggregate_decayed_cg(parsed):
    """Aggregate decayed CG fields to ground deposition and air concentration.

    Species sharing a HYSPLIT level are summed. Level 00000 is ground
    deposition; air concentration is the maximum summed non-zero level. The
    returned grid is the maximum over all CG time frames.
    """
    frames = parsed.get("frames", []); fields = parsed.get("fields", [])
    by_level = {}
    for fld in fields:
        level = fld[-5:] if len(fld) >= 5 else ""
        by_level.setdefault(level, []).append(fld)
    dep_fields = by_level.get("00000", [])
    air_levels = {lv: fs for lv, fs in by_level.items() if lv and lv != "00000"}
    acc = {}
    for fr in frames:
        for i, (lat, lon) in enumerate(zip(fr["lat"], fr["lon"])):
            dep = sum(max(float(fr["data"][f][i]), 0.0)
                      for f in dep_fields if f in fr["data"])
            conc = max((sum(max(float(fr["data"][f][i]), 0.0)
                            for f in level_fields if f in fr["data"])
                        for level_fields in air_levels.values()), default=0.0)
            key = (round(float(lat), 5), round(float(lon), 5))
            old = acc.get(key)
            if old is None:
                acc[key] = [float(lat), float(lon), dep, conc]
            else:
                old[2] = max(old[2], dep)
                old[3] = max(old[3], conc)
    vals = list(acc.values())
    return {"lat": [x[0] for x in vals], "lon": [x[1] for x in vals],
            "dep": [x[2] for x in vals], "conc": [x[3] for x in vals],
            "dep_fields": dep_fields,
            "conc_fields": [f for fs in air_levels.values() for f in fs]}


def run_dose_pipeline(src_lat, src_lon, name, country, start_ymd, hour, run_hours,
                      source="ERA5", cs137=4.7e13, i131=1.0e15,
                      numpar=1500, maxpar=150000):
    """Standalone effective-dose run (Section 11): ONE hycs_std to build TG_, then the
    decay+dose chain. Windows-only; best-effort."""
    import datetime as dt
    if not os.path.exists(HYCS_EXE):
        return {"error": "hycs_std.exe not found in hysplit4/exec (Windows-only)."}
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return {"error": "Start date must be YYYYMMDD."}
    e_dt = s_dt + dt.timedelta(hours=abs(int(run_hours)))
    met_files = met_files_for(source, s_dt, e_dt)
    if not met_files:
        return {"error": f"No {source} met files cover this period."}
    mmddhh = s_dt.strftime("%m%d%H"); tg = f"TG_{mmddhh}"
    print(f"[DOSE] pipeline start: {name} {start_ymd} {int(hour):02d}Z  run={run_hours}h  "
          f"numpar={numpar}", flush=True)
    with _LOCK:
        cleanup_before = cleanup_hysplit_transients()
        write_setup_cfg(int(numpar), int(maxpar), True)   # fewer particles -> much faster
        write_dose_control(src_lat, src_lon, s_dt, run_hours, met_files, tg)
        for f0 in (tg, tg + ".txt"):
            fp = os.path.join(HYSPLIT_WORKING, f0)
            if os.path.exists(fp):
                try: os.remove(fp)
                except Exception: pass
        ok, hlog = TRAJ.run_hycs(HYSPLIT_WORKING, HYCS_EXE, tag="hycs_std(dose)")
    if not ok or not os.path.exists(os.path.join(HYSPLIT_WORKING, tg)):
        with _LOCK:
            cleanup_hysplit_transients()
        return {"error": "hycs_std produced no concentration output.",
                "log": [str(hlog)[-400:]]}
    # single run done -> decay + dose from the TG_ file (no second dispersion)
    result = dose_chain_from_cdump(src_lat, src_lon, name, country, s_dt, run_hours,
                                   cs137=cs137, i131=i131, conc_file=tg)
    result["storage_cleanup"] = {"before": cleanup_before}
    return result


def dose_chain_from_cdump(src_lat, src_lon, name, country, s_dt, run_hours,
                          cs137=4.7e13, i131=1.0e15, conc_file="cdump",
                          render=True):
    """Effective-dose chain that reuses an EXISTING concentration file (cdump/TG_ from a
    single hycs run — no extra dispersion):
      condecay(+TeradaEmission, decay) -> con2rem(-d0 -> DG_ dose RATE)
      -> concsum(-pDOSE -> SG_ CUMULATIVE dose) -> con2asc.
    Returns per-grid + per-district CUMULATIVE (mSv) and RATE (mSv/h) effective dose."""
    import subprocess, shutil
    for exe in (CONDECAY_EXE, CON2REM_EXE, CONCSUM_EXE, CON2ASC_EXE):
        if not os.path.exists(exe):
            return {"error": f"{os.path.basename(exe)} not found in hysplit4/exec (Windows-only)."}
    tgt = CAPITALS.get(country, MALAYSIA_TARGET)
    mmddhh = s_dt.strftime("%m%d%H")
    tg = f"TG_{mmddhh}"; cg = f"CG_{mmddhh}"; dg = f"DG_{mmddhh}"; sg = f"SG_{mmddhh}"
    W = HYSPLIT_WORKING; log = []

    def run(args, tag):
        import time as _t
        try:
            print(f"[DOSE] {tag}: {os.path.basename(args[0])} ...", flush=True)
            t0 = _t.time()
            p = subprocess.Popen(args, cwd=W, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
            out = []
            for ln in p.stdout:                    # live echo to the server terminal
                ln = ln.rstrip()
                print(f"   [{tag}] {ln}", flush=True); out.append(ln)
            p.wait(timeout=60)
            log.append(f"$ {tag}: rc={p.returncode} ({_t.time()-t0:.0f}s)")
            if out: log.append("\n".join(out[-6:]))
            print(f"[DOSE] {tag}: done rc={p.returncode} ({_t.time()-t0:.0f}s)", flush=True)
            return p.returncode == 0
        except Exception as e:
            log.append(f"{tag} could not run: {e}")
            print(f"[DOSE] {tag}: ERROR {e}", flush=True)
            return False

    src_conc = os.path.join(W, conc_file)
    if not os.path.exists(src_conc) or os.path.getsize(src_conc) == 0:
        return {"error": f"No concentration file '{conc_file}' to build dose from — run hycs first."}
    print(f"[DOSE] decay+dose from {conc_file}: {name} run={run_hours}h", flush=True)
    with _LOCK:
        write_activity_unit([{"name": "Cs-137"}, {"name": "I-131"}])   # both species dose factors
        write_terada_emission(s_dt, cs137, i131)
        if conc_file != tg:                        # condecay reads TG_ (as in the .bat)
            try:
                shutil.copy(src_conc, os.path.join(W, tg))
            except Exception as _ce:
                log.append("copy->TG_ failed: " + str(_ce))
        for f0 in (cg, dg, sg, sg + ".bin", cg + ".txt", dg + ".txt",
                   sg + ".txt", sg + ".bin.txt"):
            fp = os.path.join(W, f0)
            if os.path.exists(fp):
                try: os.remove(fp)
                except Exception: pass
        decay_ok = run([CONDECAY_EXE, "-1:1:11025.8:C137", "-2:1:8.0233:I131",
                        "+eTeradaEmission", f"+o{cg[:3]}", f"+t{mmddhh}"], "condecay")
        if not decay_ok or not os.path.exists(os.path.join(W, cg)) or \
                os.path.getsize(os.path.join(W, cg)) == 0:
            return {"error": "condecay produced no valid concentration file (CG_).",
                    "log": log[-10:]}
        cg_file = cg if os.path.exists(os.path.join(W, cg)) else tg   # fallback to raw conc
        asc_cg_ok = run([CON2ASC_EXE, "-d1", f"-i{cg_file}", f"-o{cg}", "-s1"],
                        "con2asc(CG decayed)")
        rem_ok = run([CON2REM_EXE, "-b0.925", f"-i{cg_file}", f"-o{dg}", "-s1", "-t1", "-d0",
                      "-aactivity_unit.txt", "-q1", "-e1"], "con2rem(DG rate)")
        if not rem_ok or not os.path.exists(os.path.join(W, dg)) or \
                os.path.getsize(os.path.join(W, dg)) == 0:
            return {"error": "con2rem produced no dose file (DG_).", "log": log[-10:]}
        sum_ok = run([CONCSUM_EXE, f"-i{dg}", f"-o{sg}", "-l", "-pDOSE"],
                     "concsum(SG cumulative)")
        asc_dg_ok = run([CON2ASC_EXE, "-d1", f"-i{dg}", f"-o{dg}", "-s1"],
                        "con2asc(DG)")
        # concsum writes the cumulative dose as SG_<stamp>.bin -> con2asc reads the .bin
        sg_bin = sg + ".bin"
        sg_in = sg_bin if os.path.exists(os.path.join(W, sg_bin)) else sg
        sg_ok = sum_ok and any(os.path.exists(os.path.join(W, x)) and
                              os.path.getsize(os.path.join(W, x)) > 0
                              for x in (sg_bin, sg))
        if sg_ok:
            sg_ok = run([CON2ASC_EXE, "-d1", f"-i{sg_in}", f"-o{sg}", "-s1"],
                        "con2asc(SG)")

    start_ymd = s_dt.strftime("%Y%m%d"); hour = s_dt.hour
    cg_txt = os.path.join(W, cg + ".txt")
    dg_txt = os.path.join(W, dg + ".txt")
    sg_txt = next((os.path.join(W, c) for c in (sg + ".txt", sg + ".bin.txt")
                   if os.path.exists(os.path.join(W, c))), os.path.join(W, sg + ".txt"))
    if not asc_cg_ok or not os.path.exists(cg_txt) or os.path.getsize(cg_txt) == 0:
        return {"error": "Decayed concentration ASCII (CG_) not produced.", "log": log[-12:]}
    if not asc_dg_ok or not os.path.exists(dg_txt) or os.path.getsize(dg_txt) == 0:
        return {"error": "Dose ASCII (DG_) not produced.", "log": log[-12:]}
    if not sg_ok or not os.path.exists(sg_txt) or os.path.getsize(sg_txt) == 0:
        return {"error": "Cumulative dose ASCII (SG_) not produced.", "log": log[-12:]}
    # Parse each large ASCII file once, then reuse the frames for maps and the
    # exact grid-to-GADM district assignment below.
    cg_parsed = TRAJ.parse_con2asc_frames(cg_txt)
    dg_parsed = TRAJ.parse_con2asc_frames(dg_txt)
    sg_parsed = TRAJ.parse_con2asc_frames(sg_txt)
    if not cg_parsed.get("frames") or not cg_parsed.get("fields"):
        return {"error": "CG ASCII contains no decayed concentration fields.", "log": log[-12:]}
    if not dg_parsed.get("frames") or not dg_parsed.get("fields"):
        return {"error": "DG ASCII contains no dose frames/fields.", "log": log[-12:]}
    if not sg_parsed.get("frames") or not sg_parsed.get("fields"):
        return {"error": "SG ASCII contains no cumulative-dose frames/fields.", "log": log[-12:]}
    rate_acc = _aggregate_dose_parsed(dg_parsed, "peak")              # mSv/h peak
    ratem_acc = _aggregate_dose_parsed(dg_parsed, "mean")             # mSv/h mean
    cum_acc = _aggregate_dose_parsed(sg_parsed, "sum")                # mSv cumulative
    # grids
    rlats = [v[0] for v in rate_acc.values()]; rlons = [v[1] for v in rate_acc.values()]
    cvals = [cum_acc.get(k, [0, 0, 0])[2] for k in rate_acc]
    rvals = [v[2] for v in rate_acc.values()]
    # districts
    D = load_districts() if country == "Malaysia" else []
    malaysia_cumulative_peak = None
    if D and cum_acc:
        dose_points = list(cum_acc.values())
        dose_di = DIST.assign_points([point[0] for point in dose_points],
                                     [point[1] for point in dose_points], D)
        candidates = [(point, int(di)) for point, di in zip(dose_points, dose_di)
                      if int(di) >= 0 and float(point[2]) > 0]
        if candidates:
            point, di = max(candidates, key=lambda item: float(item[0][2]))
            final_sg_frame = (sg_parsed.get("frames") or [{}])[-1]
            malaysia_cumulative_peak = {
                "value_mSv": float(point[2]),
                "lat": round(float(point[0]), 4), "lon": round(float(point[1]), 4),
                "district": D[di].get("name", ""), "state": D[di].get("state", ""),
                "time": pretty_time_label(final_sg_frame.get("label", "End of run")),
                "positive_points": len(candidates)}
    dist_rows = []; decayed_rows = []; decayed_fig = None
    if D and rate_acc:
        district_dose = _district_dose_from_parsed(dg_parsed, sg_parsed, D)
        for di, dose in district_dose.items():
            cx, cy = DIST._centroid(D[di])
            dist_rows.append({"di": di, "name": D[di]["name"], "state": D[di]["state"],
                              "lat": round(cy, 4), "lon": round(cx, 4),
                              # Preserve full precision; Table 10 formats scientific notation.
                              "cum_mSv": dose["cum_mSv"],
                              "rate_mSvh": dose["rate_mSvh"],
                              "rate_mean_mSvh": dose["rate_mean_mSvh"]})
        dist_rows.sort(key=lambda r: -r["cum_mSv"])
    if D:
        cg_grid = _aggregate_decayed_cg(cg_parsed)
        if cg_grid["lat"]:
            cg_res = DIST.analyze(cg_grid["lat"], cg_grid["lon"],
                                  cg_grid["dep"], cg_grid["conc"], D)
            decayed_rows = cg_res["rows"]
            activity_min = float(dispersion_reach_setting()["activity_min"])
            if activity_min > 0:
                decayed_rows = [row for row in decayed_rows
                                if float((row.get("concentration") or {}).get("max") or 0.0)
                                >= activity_min]
            if render:
                try:
                    affected = [r["district"] for r in decayed_rows]
                    dpng = DIST.plot_district_map(
                        D, cg_grid["lat"], cg_grid["lon"], cg_grid["dep"], affected,
                        (src_lat, src_lon), tgt, species="CG decayed total",
                        src_name=name, target_name=country)
                    decayed_fig = "data:image/png;base64," + base64.b64encode(dpng).decode()
                except Exception as exc:
                    log.append("CG district map failed: " + str(exc))
    # dose maps (cumulative + rate), same style as the other dispersion plots
    dose_fig = None; rate_fig = None
    if render:
        try:
            clats = [v[0] for v in cum_acc.values()]; clons = [v[1] for v in cum_acc.values()]
            cull = [v[2] for v in cum_acc.values()]
            png = RD.plot_cumulative_dose_activity(
                clats, clons, cull, (src_lat, src_lon), tgt, name, country,
                title=f"Cumulative effective dose (mSv): {name} → {country}",
                subtitle="Integrated exposure density", alpha=0.01)
            dose_fig = "data:image/png;base64," + base64.b64encode(png).decode()
        except Exception as _e:
            log.append("cum map failed: " + str(_e))
        try:
            png = RD.plot_conc_contour(
                rlats, rlons, rvals, (src_lat, src_lon), tgt, name, country,
                title=f"Effective dose RATE (mSv/h): {name} → {country}")
            rate_fig = "data:image/png;base64," + base64.b64encode(png).decode()
        except Exception as _e:
            log.append("rate map failed: " + str(_e))
    ct_cum = max(cum_acc.get((round(tgt[0], 3), round(tgt[1], 3)), [0, 0, 0])[2],
                 max(cvals) if cvals else 0.0, 0.0)
    output_files = [cg + ".txt", dg + ".txt", (sg + ".txt") if sg_ok else ""]
    _DOSE_CACHE["last"] = {"rows": dist_rows, "tag": f"{name}_{start_ymd}{int(hour):02d}",
                           "files": output_files}
    return {"ok": True, "fig": dose_fig, "fig_rate": rate_fig, "districts": dist_rows,
            "decayed_districts": decayed_rows, "decayed_district_fig": decayed_fig,
            "cg_dep_fields": cg_grid["dep_fields"] if D and 'cg_grid' in locals() else [],
            "cg_conc_fields": cg_grid["conc_fields"] if D and 'cg_grid' in locals() else [],
            "n_points": len(rate_acc),
            "max_cum_mSv": round(max(cvals) if cvals else 0.0, 6),
            "malaysia_cumulative_peak": malaysia_cumulative_peak,
            "max_rate_mSvh": round(max(rvals) if rvals else 0.0, 6),
            "files": [f for f in output_files if f],
            "log": log[-14:]}


def hysplit_plume_coverage_area(frames, fields, grid_res, threshold_frac=1e-3):
    """Union area where any HYSPLIT species/level exceeds its own peak fraction.

    Fields can carry different units (air Bq/m3 versus deposition Bq/m2), so they
    are normalised independently before taking their spatial union.
    """
    peaks = {fld: 0.0 for fld in fields}
    values = {}
    coords = {}
    for fr in frames:
        for fld in fields:
            vv = fr["data"].get(fld)
            if vv is None:
                continue
            for i, raw in enumerate(vv):
                val = max(float(raw), 0.0)
                peaks[fld] = max(peaks[fld], val)
                key = (round(float(fr["lat"][i]), 7), round(float(fr["lon"][i]), 7))
                coords[key] = (float(fr["lat"][i]), float(fr["lon"][i]))
                cell = values.setdefault(key, {})
                cell[fld] = max(cell.get(fld, 0.0), val)
    lats = []; lons = []; scores = []
    for key, point in coords.items():
        score = max((values.get(key, {}).get(fld, 0.0) / peaks[fld]
                     for fld in fields if peaks.get(fld, 0.0) > 0), default=0.0)
        lats.append(point[0]); lons.append(point[1]); scores.append(score)
    return RD.plume_coverage_area_km2(lats, lons, scores,
                                      dlat=float(grid_res), dlon=float(grid_res),
                                      threshold_frac=float(threshold_frac))


def fast_con2asc_summary(path, grid_res, threshold_frac=1e-3,
                         collect_frame_centroids=False):
    """Vectorised, bounded-memory summary of one archived con2asc CDUMP.

    Multi-dispersion needs maxima, first arrival, coverage and optional frame
    centroids—not the full Python object tree used by the interactive slider.
    Loading the numeric block once with NumPy and reducing it here avoids three
    full Python traversals per file.  The returned arrays are compact (one row
    per unique plume cell) and are discarded as soon as that scenario is merged.
    """
    try:
        header = None; header_index = None; delimiter = None
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line_index, line in enumerate(fh):
                if not line.strip():
                    continue
                low = line.lower()
                if "lat" in low and "lon" in low:
                    header = line.strip(); header_index = line_index
                    delimiter = "," if "," in line else None
                    break
                if line_index >= 12:
                    break
        if header is None:
            return {"ok": False, "error": "No LAT/LON header; legacy parser required"}
        columns = ([part.strip() for part in header.split(",")]
                   if delimiter else header.split())
        lower = [column.lower() for column in columns]
        ilat = next(i for i, column in enumerate(lower) if column == "lat" or "lat" in column)
        ilon = next(i for i, column in enumerate(lower) if column == "lon" or "lon" in column)
        base = max(ilat, ilon)
        field_indices = list(range(base + 1, len(columns)))
        fields = [columns[i] for i in field_indices]
        if not fields:
            return {"ok": False, "error": "No activity fields in CDUMP header"}
        data = np.loadtxt(path, dtype=np.float64, delimiter=delimiter,
                          skiprows=header_index + 1, ndmin=2)
        if data.size == 0 or data.shape[1] <= base:
            return {"ok": False, "error": "CDUMP numeric block is empty"}
        lats = data[:, ilat]; lons = data[:, ilon]
        raw_values = data[:, field_indices]
        values = np.maximum(np.nan_to_num(raw_values, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        totals = values.sum(axis=1)
        # Preserve the established five-character level convention.  This is
        # intentionally identical to the former multi-dispersion loop.
        dep_mask = np.asarray([str(field)[-5:] == "00000" for field in fields], bool)
        air_mask = ~dep_mask
        row_dep = values[:, dep_mask].max(axis=1) if dep_mask.any() else np.zeros(len(data))
        row_conc = values[:, air_mask].max(axis=1) if air_mask.any() else np.zeros(len(data))

        # Retain radionuclide-resolved maxima. HYSPLIT field labels in these
        # archives are <species><five-digit level>, e.g. C13700000 (ground) and
        # C13700010 (air at 10 m). The former implementation collapsed Cs-137
        # and I-131 before district attribution, which prevented a defensible
        # radionuclide-specific robustness audit.
        species_prefixes = sorted({str(field)[:-5].upper() for field in fields
                                   if len(str(field)) > 5})
        species_rows = {}
        for prefix in species_prefixes:
            member = np.asarray([str(field)[:-5].upper() == prefix
                                 for field in fields], bool)
            member_dep = member & dep_mask
            member_air = member & air_mask
            species_rows[prefix] = {
                "dep": (values[:, member_dep].max(axis=1)
                        if member_dep.any() else np.zeros(len(data))),
                "conc": (values[:, member_air].max(axis=1)
                         if member_air.any() else np.zeros(len(data))),
                "fields": [str(field) for field, keep_field
                           in zip(fields, member) if keep_field],
            }

        # Coordinate key is exactly the former round(lat/lon, 2) grid key.
        lat_key = np.rint(lats * 100.0).astype(np.int64)
        lon_key = np.rint(lons * 100.0).astype(np.int64)
        encoded = (lat_key + 10000) * np.int64(100000) + (lon_key + 20000)
        _, first, inverse = np.unique(encoded, return_index=True, return_inverse=True)
        ncell = len(first)
        max_tot = np.zeros(ncell); max_dep = np.zeros(ncell); max_conc = np.zeros(ncell)
        np.maximum.at(max_tot, inverse, totals)
        np.maximum.at(max_dep, inverse, row_dep)
        np.maximum.at(max_conc, inverse, row_conc)
        species_cells = {}
        for prefix, rows in species_rows.items():
            species_dep = np.zeros(ncell, dtype=np.float64)
            species_conc = np.zeros(ncell, dtype=np.float64)
            np.maximum.at(species_dep, inverse, rows["dep"])
            np.maximum.at(species_conc, inverse, rows["conc"])
            species_cells[prefix] = {
                "dep": species_dep, "conc": species_conc,
                "fields": rows["fields"],
            }

        time_indices = [i for i in range(min(ilat, ilon)) if i not in (ilat, ilon)]
        if time_indices:
            time_data = np.rint(data[:, time_indices]).astype(np.int64)
            multipliers = np.asarray([10 ** (3 * (len(time_indices) - i - 1))
                                      for i in range(len(time_indices))], np.int64)
            time_key = time_data @ multipliers
            _, frame_inverse = np.unique(time_key, return_inverse=True)
        else:
            frame_inverse = np.zeros(len(data), dtype=np.int64)
        first_frame = np.full(ncell, np.iinfo(np.int32).max, dtype=np.int64)
        positive_rows = totals > 0
        if positive_rows.any():
            np.minimum.at(first_frame, inverse[positive_rows], frame_inverse[positive_rows])
        first_frame[first_frame == np.iinfo(np.int32).max] = -1

        # Per-field maxima are retained only long enough to reproduce the
        # field-normalised union coverage calculation.
        cell_fields = np.zeros((ncell, len(fields)), dtype=np.float64)
        np.maximum.at(cell_fields, inverse, values)
        peaks = values.max(axis=0)
        valid_fields = peaks > 0
        if valid_fields.any():
            coverage_scores = np.max(cell_fields[:, valid_fields] / peaks[valid_fields], axis=1)
        else:
            coverage_scores = np.zeros(ncell)
        area_info = RD.plume_coverage_area_km2(
            lats[first], lons[first], coverage_scores,
            dlat=float(grid_res), dlon=float(grid_res),
            threshold_frac=float(threshold_frac))

        frame_centroids = []
        if collect_frame_centroids and positive_rows.any():
            nframes = int(frame_inverse.max()) + 1
            weights = np.bincount(frame_inverse, weights=totals, minlength=nframes)
            weighted_lat = np.bincount(frame_inverse, weights=lats * totals, minlength=nframes)
            weighted_lon = np.bincount(frame_inverse, weights=lons * totals, minlength=nframes)
            frame_centroids = [(i, weighted_lat[i] / weights[i], weighted_lon[i] / weights[i])
                               for i in range(nframes) if weights[i] > 0]

        keep = (max_tot > 0) | (max_dep > 0) | (max_conc > 0)
        species_summary = {
            prefix: {
                "fields": item["fields"],
                "max_dep": item["dep"][keep],
                "max_conc": item["conc"][keep],
                "global_max_dep": float(item["dep"][keep].max()) if keep.any() else 0.0,
                "global_max_conc": float(item["conc"][keep].max()) if keep.any() else 0.0,
            }
            for prefix, item in species_cells.items()
        }
        return {
            "ok": True, "fields": fields,
            "depf": next((field for field in fields if str(field)[-5:] == "00000"), None),
            "lats": lats[first][keep], "lons": lons[first][keep],
            "max_tot": max_tot[keep], "max_dep": max_dep[keep],
            "max_conc": max_conc[keep], "first_frame": first_frame[keep],
            "cmax": float(max_tot[keep].max()) if keep.any() else 0.0,
            "gmd": float(max_dep[keep].max()) if keep.any() else 0.0,
            "gmc": float(max_conc[keep].max()) if keep.any() else 0.0,
            "species": species_summary,
            "area_info": area_info, "frame_centroids": frame_centroids,
            "rows_read": int(len(data)), "cells": int(keep.sum()),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def run_hysplit_dispersion(lat, lon, name, country, tgt, start_ymd, hour,
                           run_hours, metsrc, height=20.0,
                           grid_res=0.10, grid_span=60.0, out_every=3, nuclides=None,
                           numpar=2500, maxpar=500000, part_output=False, render=True,
                           dose_control=False):
    """Concentration dispersion via hycs_std.exe -> cdump -> con2asc -> contour.
    Windows-only (like the trajectory model). Returns a JSON-ready dict."""
    import datetime as dt
    if not os.path.exists(HYCS_EXE):
        return {"error": f"hycs_std.exe not found in hysplit4/exec."}
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return {"error": "Start date must be YYYYMMDD."}
    e_dt = s_dt + dt.timedelta(hours=abs(int(run_hours)))
    met_files = met_files_for(metsrc, s_dt, e_dt)
    if not met_files:
        return {"error": f"No {metsrc} met files cover this period."}
    start = (s_dt.year % 100, s_dt.month, s_dt.day, s_dt.hour)
    pollutants = None
    if nuclides:
        pollutants = []
        for nc in nuclides[:7]:                 # HYSPLIT caps the pollutant count
            pre = RADIONUCLIDES.get(nc.get("name"))
            if not pre:
                continue
            try:
                rate = float(nc.get("rate", 1.0))
            except Exception:
                rate = 1.0
            eh = nc.get("hours")
            try:
                eh = int(eh) if eh not in (None, "") else abs(int(run_hours))
            except Exception:
                eh = abs(int(run_hours))
            pollutants.append({"id": pre["id"], "rate": rate, "emit_hours": eh,
                               "particle": pre["particle"], "drydep": pre["drydep"],
                               "wet": pre["wet"], "halflife": pre["halflife"],
                               "resusp": pre["resusp"]})
        if not pollutants:
            pollutants = None
    # dose_control=True writes the SAME CONTROL as the proven .bat (2 species C137/I131,
    # levels 0/10/20/30, 0.05 grid, matching deposition) so the ONE cdump produced can be
    # decayed into effective dose by condecay->con2rem. Otherwise build the normal
    # concentration CONTROL for the plume image.
    text = None
    if not dose_control:
        text = TRAJ.build_conc_control(start, (lat, lon, height), int(run_hours),
                                       met_files, "cdump", emit_hours=abs(int(run_hours)),
                                       grid_spacing=(grid_res, grid_res),
                                       grid_span=(grid_span, grid_span),
                                       sample_interval=(0, int(out_every), 0),
                                       pollutants=pollutants)
    os.makedirs(DISP_OUT, exist_ok=True)
    # Keep only the small CONTROL copy for reproducibility. The potentially
    # 100+ MB ASCII concentration file remains temporary in HYSPLIT_WORKING.
    if text is not None:
        try:
            with open(os.path.join(DISP_OUT, f"CONTROL_conc_{name}_{start_ymd}.txt"),
                      "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except Exception:
            pass
    with _LOCK:
        # Every dispersion starts from a clean working set. Parsed trajectory,
        # concentration and dose data live in memory caches, not in old dumps.
        cleanup_hysplit_transients()
        # particle count + optional particle-position output (PARDUMP) via SETUP.CFG
        try:
            write_setup_cfg(numpar, maxpar, part_output)
        except Exception as _se:
            print("write SETUP.CFG failed:", _se)
        # Write the CONTROL. The dose CONTROL (output "cdump") mirrors the .bat so the
        # single cdump is compatible with the condecay->con2rem dose chain.
        if dose_control:
            write_dose_control(lat, lon, s_dt, int(run_hours), met_files, "cdump")
        else:
            TRAJ.write_conc_control(HYSPLIT_CONTROL, text)
        ok, log = TRAJ.run_hycs(HYSPLIT_WORKING, HYCS_EXE)
        if not ok:
            return {"error": "hycs_std could not run (Windows-only executable).",
                    "control": text, "log": log[-1500:]}
        cdump = os.path.join(HYSPLIT_WORKING, "cdump")
        if not os.path.exists(cdump) or os.path.getsize(cdump) == 0:
            return {"error": "hycs_std finished but produced no cdump. Check that the "
                    "met file covers the period and the source is inside the domain.",
                    "control": text, "log": log[-1500:]}
        ok2, txt_path, log2 = TRAJ.run_con2asc(HYSPLIT_WORKING, CON2ASC_EXE, "cdump")
        if not ok2 or not txt_path:
            return {"error": "con2asc failed to convert cdump to ASCII.",
                    "log": (log + "\n" + (log2 or ""))[-1500:]}
        parsed = TRAJ.parse_con2asc_frames(txt_path)
    frames = parsed["frames"]; fields = parsed["fields"]
    if not frames or not fields:
        return {"error": "ASCII output parsed to zero frames/fields.",
                "ascii": os.path.basename(txt_path)}
    # global extent so every time-step shares the same map window
    alat = [v for fr in frames for v in fr["lat"]]
    alon = [v for fr in frames for v in fr["lon"]]
    pad = 3.0
    extent = (min(alon) - pad, max(alon) + pad, min(alat) - pad, max(alat) + pad)
    labels = [pretty_time_label(fr["label"]) for fr in frames]
    # Shared reach test: maximum AIR activity inside the full receptor-country
    # region. Level 00000 deposition is excluded because its unit is Bq/m2.
    df = fields[0]
    air_fields = [fld for fld in fields if not str(fld).endswith("00000")]
    reach_fields = air_fields or [df]
    ca_lat = []; ca_lon = []; ca_val = []
    bbox = COUNTRY_BBOX.get(country)
    receptor_activity = 0.0; scenario_peak = 0.0
    for fr in frames:
        for i, (la, lo) in enumerate(zip(fr["lat"], fr["lon"])):
            val = max((max(float(fr["data"].get(fld, [0.0] * len(fr["lat"]))[i]), 0.0)
                       for fld in reach_fields), default=0.0)
            ca_lat.append(la); ca_lon.append(lo); ca_val.append(val)
            scenario_peak = max(scenario_peak, val)
            inside = (bbox[0] <= la <= bbox[1] and bbox[2] <= lo <= bbox[3]) if bbox else (
                abs(la - tgt[0]) <= 1.5 and abs(lo - tgt[1]) <= 1.5)
            if inside:
                receptor_activity = max(receptor_activity, val)
    reaches, ratio, reach_setting = dispersion_reach_decision(
        receptor_activity, scenario_peak)
    _DISP_CACHE["last"] = {"frames": frames, "fields": fields, "labels": labels,
                           "src": (lat, lon), "tgt": tgt, "name": name,
                           "country": country, "extent": extent,
                           "month": MONTHS[s_dt.month - 1], "year": s_dt.year,
                           "start_ymd": start_ymd, "hour": int(hour),
                           "run_hours": int(run_hours), "metsrc": metsrc}
    fr0 = frames[0]
    if render:
        png = RD.plot_dose_frame(fr0["lat"], fr0["lon"], fr0["data"][df], (lat, lon), tgt,
                                 field=df, time_label=labels[0], target_name=country,
                                 extent=extent)
    else:
        png = b""
    # full-run footprint: per grid point, the PEAK of the summed fields over ALL
    # time steps -> the whole cdump in one figure (used by the Full Simulation section)
    accf = {}
    for fr in frames:
        la = fr["lat"]; lo = fr["lon"]; data = fr["data"]
        for i in range(len(la)):
            tot = 0.0
            for fld in fields:
                vv = data.get(fld)
                if vv is not None:
                    tot += max(vv[i], 0.0)
            key = (round(la[i], 4), round(lo[i], 4))
            cur = accf.get(key)
            if cur is None or tot > cur[2]:
                accf[key] = (la[i], lo[i], tot)
    flat = list(accf.values())
    actual_grid_res = 0.05 if dose_control else float(grid_res)
    coverage = hysplit_plume_coverage_area(frames, fields, actual_grid_res, 1e-3)
    if render:
        full_png = RD.plot_dose_frame([x[0] for x in flat], [x[1] for x in flat],
                                      [x[2] for x in flat], (lat, lon), tgt,
                                      field="Total activity",
                                      time_label="Full run - peak over all time steps",
                                      target_name=country, extent=extent)
    else:
        full_png = b""
    particles = None
    if part_output:
        pr = run_par2asc()
        if pr.get("ok"):
            particles = pr.get("particles")
    return {"ok": True, "engine": "hysplit", "name": name, "country": country,
            "n_frames": len(frames), "fields": fields, "labels": labels,
            "n_points": len(fr0["lat"]), "reaches": bool(reaches),
            "coverage_area_km2": round(coverage["area_km2"], 1),
            "coverage_cells": coverage["n_cells"], "coverage_threshold_pct": 0.1,
            "receptor_ratio": round(ratio, 5),
            "receptor_activity": receptor_activity,
            "reach_activity_setting": reach_setting,
            "ascii": os.path.basename(txt_path), "ascii_temporary": True,
            "particles": particles,
            "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
            "full_fig": "data:image/png;base64," + base64.b64encode(full_png).decode()}


def match_plant(lat, lon, tol_km=25.0):
    """Match a source lat/lon to the nearest NPP in the dataset (within tol)."""
    best = None; bd = 1e9
    for p in load_reactors():
        d = RD.haversine_km(lat, lon, p["lat"], p["lon"])
        if d < bd:
            bd = d; best = p
    if best and bd <= tol_km:
        return {"name": best["name"], "country": best.get("country", ""),
                "status": best.get("status", "other"), "mw": best.get("mw", 0.0)}
    return {"name": f"Source {lat:.2f},{lon:.2f}", "country": "", "status": "other", "mw": 0.0}


def register_risk_source(lat, lon, rows_by_traj, starts, period_tag):
    """Store a processed source + its generated trajectories for trajectory-based risk."""
    info = match_plant(lat, lon)
    key = f"{round(lat,3)},{round(lon,3)}"
    _RISK_SOURCES[key] = {"lat": lat, "lon": lon, "name": info["name"],
                          "country": info["country"], "status": info["status"],
                          "mw": info["mw"], "rows_by_traj": rows_by_traj,
                          "starts": starts, "n_traj": len(rows_by_traj),
                          "period": period_tag}
    return info


def _compass16(deg):
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW",
            "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg % 360) / 22.5 + 0.5) % 16]


def sample_source_env(mylist, start_int, end_int, lat, lon):
    """Sample the source weather and turbulence drivers in one 2-D GRIB pass.

    Values are nearest-grid-point ERA5 values.  Besides the transport wind, this
    retains the actual friction velocity (u*), temperature, pressure, PBL height,
    precipitation and terrain needed to explain a full simulation.
    """
    samples = {}
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        with open(path, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > end_int:
                    ec.codes_release(gid); break
                if d < start_int:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn in ("10u", "10v", "2t", "sp", "msl", "blh", "zust", "tp", "z"):
                    tm = int(ec.codes_get(gid, "validityTime"))
                    val = ec.codes_grib_find_nearest(gid, lat, lon)[0]["value"]
                    samples.setdefault((int(d), tm), {})[sn] = float(val)
                ec.codes_release(gid)
    series = []
    for (d, tm), rec in sorted(samples.items()):
        if "10u" not in rec or "10v" not in rec:
            continue
        u = rec["10u"]; v = rec["10v"]
        series.append({
            "timestamp": f"{d:08d} {tm // 100:02d}Z", "date": d, "time": tm,
            "u": u, "v": v, "wind_speed": math.hypot(u, v),
            "temp_c": rec.get("2t", float("nan")) - 273.15,
            "sp_hpa": rec.get("sp", float("nan")) / 100.0,
            "msl_hpa": rec.get("msl", float("nan")) / 100.0,
            "blh_m": rec.get("blh", float("nan")),
            "ustar_ms": rec.get("zust", float("nan")),
            "precip_mm": max(rec.get("tp", 0.0), 0.0) * 1000.0,
            "terrain_m": rec.get("z", float("nan")) / 9.80665,
        })
    if not series:
        return None

    u = np.array([r["u"] for r in series], float)
    v = np.array([r["v"] for r in series], float)
    n = len(series)
    um, vm = float(u.mean()), float(v.mean())
    speed = math.hypot(um, vm)
    from_dir = (270.0 - math.degrees(math.atan2(vm, um))) % 360.0
    to_dir = (from_dir + 180.0) % 360.0
    # circular std of instantaneous transport direction
    trans = np.radians((270.0 - np.degrees(np.arctan2(v, u))) % 360.0 + 180.0)
    R = np.hypot(np.mean(np.cos(trans)), np.mean(np.sin(trans)))
    dir_std = float(np.degrees(np.sqrt(max(-2.0 * np.log(max(R, 1e-6)), 0.0))))

    key_var = {"wind_speed": "wspd", "temp_c": "t2m", "sp_hpa": "sp",
               "msl_hpa": "msl", "blh_m": "blh", "ustar_ms": "zust",
               "precip_mm": "tp"}
    cleaned_values = {}
    outlier_counts = {}
    for key, var_name in key_var.items():
        vals = np.asarray([r.get(key, float("nan")) for r in series], float)
        vals, rejected = filter_weather_outliers(vals, var_name)
        cleaned_values[key] = vals
        outlier_counts[key] = int(rejected.sum())
    cleaned_series = [dict(r) for r in series]
    for key, vals in cleaned_values.items():
        for i, value in enumerate(vals):
            cleaned_series[i][key] = float(value) if np.isfinite(value) else float("nan")

    def _stat(key, fn=np.mean):
        vals = cleaned_values.get(key)
        if vals is None:
            vals = np.asarray([r.get(key, float("nan")) for r in series], float)
        vals = vals[np.isfinite(vals)]
        return float(fn(vals)) if vals.size else None

    return {"mean_u": um, "mean_v": vm, "speed": speed,
            "mean_wind_speed": _stat("wind_speed"),
            "max_wind_speed": _stat("wind_speed", np.max),
            "from_dir": from_dir, "to_dir": to_dir,
            "dir_std": min(max(dir_std, 3.0), 80.0),
            "mean_blh": _stat("blh_m"), "min_blh": _stat("blh_m", np.min),
            "max_blh": _stat("blh_m", np.max),
            "mean_ustar": _stat("ustar_ms"), "max_ustar": _stat("ustar_ms", np.max),
            "mean_temp_c": _stat("temp_c"), "min_temp_c": _stat("temp_c", np.min),
            "max_temp_c": _stat("temp_c", np.max),
            "mean_sp_hpa": _stat("sp_hpa"), "mean_msl_hpa": _stat("msl_hpa"),
            "terrain_m": _stat("terrain_m"),
            "total_precip": round(float(np.nansum(cleaned_values["precip_mm"])), 1),
            "series": cleaned_series, "outliers_removed": outlier_counts, "n_obs": n}


def _met_offset_hours(s_dt, metsrc):
    cfg = MET_SOURCES.get(metsrc, MET_SOURCES["ERA5"])
    if cfg.get("gran") == "monthly":
        return (s_dt.day - 1) * 24 + s_dt.hour
    wk_start = ((s_dt.day - 1) // 7) * 7 + 1
    import datetime as dt
    base = s_dt.replace(day=wk_start, hour=0, minute=0, second=0, microsecond=0)
    return int((s_dt - base).total_seconds() // 3600)


def parse_profile_txt(text):
    """Tolerant parse of HYSPLIT profile.txt -> list of level dicts with the
    columns present (e.g. PRES/HGTS/TEMP/UWND/VWND/WWND/RELH)."""
    KNOWN = {"HGTS", "PRES", "PRSS", "TEMP", "TPOT", "UWND", "VWND", "WWND",
             "RELH", "SPHU", "DIFR", "DIFW", "TKEN"}
    lines = text.splitlines()
    hdr_i = None; cols = None
    for i, ln in enumerate(lines):
        toks = ln.replace("/", " ").split()
        up = [t.upper() for t in toks]
        if sum(1 for t in up if t in KNOWN) >= 3:
            hdr_i = i; cols = up; break
    if hdr_i is None:
        return {"columns": [], "levels": []}
    levels = []
    for ln in lines[hdr_i + 1:]:
        toks = ln.split()
        if len(toks) < len(cols):
            continue
        try:
            vals = [float(t) for t in toks[:len(cols)]]
        except ValueError:
            continue
        levels.append(dict(zip(cols, vals)))
    return {"columns": cols, "levels": levels}


def run_profile_tool(lat, lon, start_ymd, hour, metsrc):
    """Run profile.exe -> vertical sounding at the source. Windows-only; graceful."""
    import datetime as dt, subprocess
    if not os.path.exists(PROFILE_EXE):
        return {"error": "profile.exe not found in hysplit4/exec."}
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return {"error": "Bad start date."}
    met = met_files_for(metsrc, s_dt, s_dt)
    if not met:
        return {"error": f"No {metsrc} met file for this time."}
    d, name = met[0]
    off = _met_offset_hours(s_dt, metsrc)
    out = os.path.join(HYSPLIT_WORKING, "profile.txt")
    try:
        if os.path.exists(out):
            os.remove(out)
    except Exception:
        pass
    args = [PROFILE_EXE, f"-d{d}", f"-f{name}", f"-y{lat:.4f}", f"-x{lon:.4f}",
            f"-o{off}", "-n1"]
    try:
        proc = subprocess.run(args, cwd=HYSPLIT_WORKING, timeout=300,
                              capture_output=True, text=True)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception as e:
        return {"error": f"profile.exe could not run (Windows-only): {e}"}
    if not os.path.exists(out):
        return {"error": "profile.exe produced no profile.txt.", "log": log[-1200:],
                "cmd": " ".join(args)}
    with open(out, "r", errors="replace") as fh:
        raw = fh.read()
    parsed = parse_profile_txt(raw)
    return {"ok": True, "raw": raw[:8000], "columns": parsed["columns"],
            "levels": parsed["levels"], "cmd": " ".join(args)}


def run_vmixing_tool(lat, lon, start_ymd, hour, metsrc, run_hours=6):
    """Run vmixing.exe using a CONTROL file (the way HYSPLIT expects) at the source
    point, and capture the CONTROL input + the boundary-layer stability/mixing output.
    Windows-only; best-effort."""
    import datetime as dt, subprocess
    if not os.path.exists(VMIXING_EXE):
        return {"error": "vmixing.exe not found in hysplit4/exec."}
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return {"error": "Bad start date."}
    e_dt = s_dt + dt.timedelta(hours=int(run_hours))
    met = met_files_for(metsrc, s_dt, e_dt)
    if not met:
        return {"error": f"No {metsrc} met file for this time."}
    mm = s_dt.month
    try:
        tpl = TRAJ.read_control_template(traj_template_path())
        ctrl, _mf = TRAJ.build_control(s_dt.year, mm, s_dt.day, s_dt.hour,
                                       [(lat, lon, 10.0)], int(run_hours), tpl, met_files=met)
    except Exception as e:
        return {"error": f"Could not build CONTROL for vmixing: {e}"}
    saved = None
    if os.path.exists(HYSPLIT_CONTROL):
        try:
            with open(HYSPLIT_CONTROL, "r", encoding="utf-8", errors="replace") as fh:
                saved = fh.read()
        except Exception:
            saved = None
    before = set(os.listdir(HYSPLIT_WORKING))
    log = ""
    try:
        with open(HYSPLIT_CONTROL, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(ctrl)
        proc = subprocess.run([VMIXING_EXE], cwd=HYSPLIT_WORKING, timeout=300,
                              capture_output=True, text=True)
        log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        ok = True
    except Exception as e:
        ok = False; log = f"vmixing.exe could not run (Windows-only): {e}"
    finally:
        if saved is not None:
            try:
                with open(HYSPLIT_CONTROL, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(saved)
            except Exception:
                pass
    after = set(os.listdir(HYSPLIT_WORKING))
    newf = [x for x in (after - before)
            if x.lower().endswith((".txt", ".cfg")) or "vmix" in x.lower() or "stb" in x.lower()]
    # read STABILITY.txt (the vmixing product) -> Pasquill time series
    stab_rows = []
    stab_path = os.path.join(HYSPLIT_WORKING, "STABILITY.txt")
    stab_txt = ""
    if os.path.exists(stab_path):
        try:
            with open(stab_path, "r", errors="replace") as fh:
                stab_txt = fh.read()
            stab_rows = parse_stability_txt(stab_txt)
        except Exception:
            pass
    raw = "----- CONTROL (input) -----\n" + ctrl + "\n----- vmixing output -----\n" + log
    if stab_txt:
        raw += "\n----- STABILITY.txt -----\n" + stab_txt
    for nf in newf:
        if nf.lower() == "stability.txt":
            continue
        try:
            with open(os.path.join(HYSPLIT_WORKING, nf), "r", errors="replace") as fh:
                raw += f"\n----- {nf} -----\n" + fh.read()
        except Exception:
            pass
    if not ok and not stab_rows:
        return {"error": "vmixing.exe could not run (Windows-only).",
                "raw": raw[:8000], "control": ctrl, "stability": []}
    return {"ok": True, "raw": raw[:8000], "files": newf, "control": ctrl,
            "stability": stab_rows}


def estimate_stability(speed, blh, hour_utc, lon):
    """Rough Pasquill-Gifford stability class from wind speed, mixing depth and a
    day/night proxy (no radiation field in ERA5). Returns (class, label, note)."""
    local_h = (hour_utc + lon / 15.0) % 24
    day = 7 <= local_h <= 18
    deep = (blh is not None and blh > 800)
    if day:
        if speed < 2:
            cls = "A-B"
        elif speed < 5:
            cls = "B-C" if deep else "C"
        else:
            cls = "D"
        conv = "convective (buoyant) turbulence" if deep else "moderate mixing"
    else:
        if speed < 2:
            cls = "F"
        elif speed < 4:
            cls = "E"
        else:
            cls = "D"
        conv = "suppressed vertical mixing"
    label = {"A-B": "very unstable", "B-C": "unstable", "C": "slightly unstable",
             "D": "neutral", "E": "slightly stable", "F": "stable"}.get(cls, "neutral")
    return cls, label, conv, ("day" if day else "night")


def source_profile_3d(month, year, dd, hh, lat, lon, top_m=4000.0):
    """Vertical profile at the source from the ERA5 3-D GRIB: pressure, height,
    temperature, potential temperature, wind (u,v) and RH per level (lower
    troposphere). Returns a height-sorted list of level dicts, or None."""
    path = find_3d(month, year)
    if not path:
        return None
    target_d = int(f"{year}{MONTHS.index(month) + 1:02d}{dd:02d}"); target_t = int(hh) * 100
    by_time = {}
    with _LOCK:
        with open(path, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > target_d:
                    ec.codes_release(gid); break
                if d < target_d:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn in ("t", "u", "v", "z", "r", "w"):
                    lv = ec.codes_get(gid, "level")
                    if lv >= 700:                        # lower troposphere only (speed)
                        t = ec.codes_get(gid, "validityTime")
                        val = ec.codes_grib_find_nearest(gid, lat, lon)[0]["value"]
                        by_time.setdefault((d, t), {}).setdefault(lv, {})[sn] = val
                ec.codes_release(gid)
    if not by_time:
        return None
    # pick the time on/nearest the requested date+hour
    exact = [(d, t) for (d, t) in by_time if d == target_d and t == target_t]
    if exact:
        key = exact[0]
    else:
        same_day = [(d, t) for (d, t) in by_time if d == target_d]
        key = (min(same_day, key=lambda k: abs(k[1] - target_t)) if same_day
               else sorted(by_time)[0])
    L = by_time[key]
    levs = []
    for p, vv in L.items():
        if all(k in vv for k in ("t", "u", "v", "z")):
            h = vv["z"] / 9.80665
            th = vv["t"] * (1000.0 / p) ** 0.2857
            levs.append({"PRES": p, "HGTS": round(h, 1), "TEMP": round(vv["t"], 2),
                         "TPOT": round(th, 2), "UWND": round(vv["u"], 2),
                         "VWND": round(vv["v"], 2),
                         "WWND": (round(vv["w"], 4) if "w" in vv else float("nan")),
                         "RELH": (round(vv["r"], 1) if "r" in vv else float("nan"))})
    levs = [x for x in levs if x["HGTS"] < top_m]
    levs.sort(key=lambda x: x["HGTS"])
    return levs or None


def env_lapse_rate(levs, dz_target=1500.0):
    """Environmental lapse rate (K/km) over the lowest ~dz_target metres."""
    if not levs or len(levs) < 2:
        return None, "n/a"
    sfc = levs[0]
    top = min(levs, key=lambda x: abs(x["HGTS"] - (sfc["HGTS"] + dz_target)))
    dz = (top["HGTS"] - sfc["HGTS"]) / 1000.0
    if abs(dz) < 0.05:
        return None, "n/a"
    elr = (sfc["TEMP"] - top["TEMP"]) / dz
    if elr >= 9.8:
        cls = "unstable (super-adiabatic)"
    elif elr >= 5.5:
        cls = "near-neutral"
    elif elr >= 0:
        cls = "stable (sub-adiabatic)"
    else:
        cls = "very stable (inversion)"
    return round(elr, 2), cls


def bulk_richardson(levs, dz_target=1000.0):
    """Bulk Richardson number over the surface layer + stability class (Ri_c=0.25)."""
    if not levs or len(levs) < 2:
        return None, "n/a"
    sfc = levs[0]
    top = min(levs[1:], key=lambda x: abs(x["HGTS"] - (sfc["HGTS"] + dz_target)))
    dz = top["HGTS"] - sfc["HGTS"]
    du = top["UWND"] - sfc["UWND"]; dv = top["VWND"] - sfc["VWND"]
    shear2 = du * du + dv * dv
    if shear2 < 1e-6 or dz <= 0:
        return None, "n/a"
    thm = (top["TPOT"] + sfc["TPOT"]) / 2.0
    rb = 9.81 * (top["TPOT"] - sfc["TPOT"]) * dz / (thm * shear2)
    if rb < 0:
        cls = "unstable (convective)"
    elif rb < 0.25:
        cls = "near-neutral / turbulent"
    else:
        cls = "stable (turbulence suppressed)"
    return round(rb, 3), cls


PSQ_INDEX = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
PSQ_LABEL = {"A": "very unstable", "B": "unstable", "C": "slightly unstable",
             "D": "neutral", "E": "slightly stable", "F": "stable", "G": "very stable"}


def parse_stability_txt(text):
    """Parse HYSPLIT vmixing STABILITY.txt -> time series of Pasquill class (PSQ),
    mixing height Zi, friction velocity u*, and vertical diffusivity."""
    import datetime as dt
    rows = []
    for ln in text.splitlines():
        t = ln.split()
        if len(t) < 8:
            continue
        try:
            yr = int(t[1]); mo = int(t[2]); da = int(t[3]); hr = int(t[4]); mn = int(t[5])
        except ValueError:
            continue
        psq = t[6]
        if len(psq) != 1 or psq.upper() not in "ABCDEFG":
            continue
        def _f(k):
            try:
                return float(t[k])
            except (ValueError, IndexError):
                return None
        d = dt.datetime(2000 + yr if yr < 100 else yr, mo, da, hr, mn)
        rows.append({"dt": d, "psq": psq.upper(), "zi": _f(7),
                     "kz10": _f(8), "ustar": _f(9), "z0": _f(10),
                     "zterr": _f(11), "kh": _f(12)})
    return rows


def _rb_index(rb):
    if rb is None:
        return None
    if rb < -0.1: return 2
    if rb < 0.0: return 3
    if rb < 0.1: return 4
    if rb < 0.25: return 5
    if rb < 1.0: return 6
    return 7


def _elr_index(elr):
    if elr is None:
        return None
    if elr >= 9.8: return 2
    if elr >= 7.0: return 3
    if elr >= 5.0: return 4
    if elr >= 2.0: return 5
    if elr >= 0.0: return 6
    return 7


def source_profiles_multi(month, year, lat, lon, target_set, top_m=4000.0):
    """3-D ERA5 profiles at several (date,time) points in a single GRIB pass.
    Returns {(date,time): [level dicts]} for keys present in target_set."""
    path = find_3d(month, year)
    if not path or not target_set:
        return {}
    max_d = max(d for (d, t) in target_set)
    raw = {}
    source_index = None
    with _LOCK:
        with open(path, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > max_d:
                    ec.codes_release(gid); break
                t = ec.codes_get(gid, "validityTime")
                if (d, t) in target_set:
                    sn = ec.codes_get(gid, "shortName")
                    if sn in ("t", "u", "v", "z"):
                        lv = ec.codes_get(gid, "level")
                        if lv >= 700:                    # lower troposphere only (speed)
                            if source_index is None:
                                source_index = int(ec.codes_grib_find_nearest(
                                    gid, lat, lon)[0]["index"])
                            val = float(ec.codes_get_values(gid)[source_index])
                            raw.setdefault((d, t), {}).setdefault(lv, {})[sn] = val
                ec.codes_release(gid)
    out = {}
    for key, L in raw.items():
        levs = []
        for p, vv in L.items():
            if all(k in vv for k in ("t", "u", "v", "z")):
                h = vv["z"] / 9.80665
                th = vv["t"] * (1000.0 / p) ** 0.2857
                levs.append({"PRES": p, "HGTS": h, "TEMP": vv["t"], "TPOT": th,
                             "UWND": vv["u"], "VWND": vv["v"]})
        levs = [x for x in levs if x["HGTS"] < top_m]
        levs.sort(key=lambda x: x["HGTS"])
        if levs:
            out[key] = levs
    return out


def source_weather_at_times(times, lat, lon, include_stability=True):
    """Read exact source weather for many UTC datetimes with one GRIB pass/month.

    This is used by trajectory clustering, where every trajectory needs weather
    at its own launch time. The optional Bulk Richardson number is derived from
    the matching 3-D lower-tropospheric profile; missing 3-D data leaves only
    ``stability_ri``/``lapse_rate`` empty without discarding the 2-D weather.
    """
    import datetime as dt
    wanted = sorted({t.replace(minute=0, second=0, microsecond=0)
                     for t in times if isinstance(t, dt.datetime)})
    cache_key = (round(float(lat), 4), round(float(lon), 4),
                 bool(include_stability), tuple(wanted))
    with _CACHE_LOCK:
        cached = _SOURCE_WEATHER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    groups = {}
    for t in wanted:
        groups.setdefault((MONTHS[t.month - 1], t.year), {})[
            (int(t.strftime("%Y%m%d")), t.hour * 100)] = t
    raw = {}
    keep = {"10u", "10v", "2t", "blh", "zust", "tp"}
    for (mon, year), key_to_dt in groups.items():
        path = find_2d(mon, year)
        if not path:
            continue
        max_d = max(k[0] for k in key_to_dt)
        source_index = None
        with _LOCK:
            with open(path, "rb") as fh:
                while True:
                    gid = ec.codes_grib_new_from_file(fh)
                    if gid is None:
                        break
                    d = int(ec.codes_get(gid, "validityDate"))
                    if d > max_d:
                        ec.codes_release(gid); break
                    tm = int(ec.codes_get(gid, "validityTime"))
                    launch = key_to_dt.get((d, tm))
                    if launch is not None:
                        sn = ec.codes_get(gid, "shortName")
                        if sn in keep:
                            if source_index is None:
                                source_index = int(ec.codes_grib_find_nearest(
                                    gid, lat, lon)[0]["index"])
                            val = ec.codes_get_values(gid)[source_index]
                            raw.setdefault(launch, {})[sn] = float(val)
                    ec.codes_release(gid)

    profiles = {}
    if include_stability:
        for (mon, year), key_to_dt in groups.items():
            try:
                p = source_profiles_multi(mon, year, lat, lon, set(key_to_dt))
                for key, levs in p.items():
                    launch = key_to_dt.get(key)
                    if launch is not None:
                        profiles[launch] = levs
            except Exception:
                pass

    out = {}
    for launch in wanted:
        rec = raw.get(launch, {})
        if "10u" not in rec or "10v" not in rec:
            continue
        u = rec["10u"]; v = rec["10v"]
        from_dir = (270.0 - math.degrees(math.atan2(v, u))) % 360.0
        ri, _ = bulk_richardson(profiles.get(launch))
        lapse, _ = env_lapse_rate(profiles.get(launch))
        out[launch] = {
            "speed": math.hypot(u, v),
            "to_dir": (from_dir + 180.0) % 360.0,
            "temp_c": (rec["2t"] - 273.15) if "2t" in rec else None,
            "blh": rec.get("blh"),
            "ustar": rec.get("zust"),
            "precip": max(rec.get("tp", 0.0), 0.0) * 1000.0,
            "stability_ri": ri,
            "lapse_rate": lapse,
        }
    with _CACHE_LOCK:
        _SOURCE_WEATHER_CACHE[cache_key] = out
        while len(_SOURCE_WEATHER_CACHE) > 3:
            _SOURCE_WEATHER_CACHE.pop(next(iter(_SOURCE_WEATHER_CACHE)))
    return out


def parse_vmixing_stability(raw):
    """Best-effort scan of vmixing.exe output for a stability descriptor."""
    if not raw:
        return None
    import re as _re
    m = _re.search(r"stab[a-z ]*[:=]?\s*([A-Fa-f0-9.\-]+)", raw, _re.I)
    if m:
        return m.group(1)
    m = _re.search(r"\b(unstable|neutral|stable)\b", raw, _re.I)
    return m.group(1) if m else None


def _haversine_distance_matrix(points_a, points_b):
    """Vectorised great-circle distance matrix in km."""
    a = np.asarray(points_a, dtype=float).reshape((-1, 2))
    b = np.asarray(points_b, dtype=float).reshape((-1, 2))
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    la1 = np.radians(a[:, 0])[:, None]; lo1 = np.radians(a[:, 1])[:, None]
    la2 = np.radians(b[:, 0])[None, :]; lo2 = np.radians(b[:, 1])[None, :]
    dla = la2 - la1; dlo = lo2 - lo1
    h = np.sin(dla / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


ERMS_REDUNDANCY_EXCLUDED_PAIRS = [
    ("Pengkalan Chepa", "Pulau Perhentian"),
]


def _erms_station_name(value):
    return " ".join(str(value or "").strip().lower().split())


def _erms_pair_is_excluded(name_a, name_b):
    pair = frozenset((_erms_station_name(name_a), _erms_station_name(name_b)))
    return any(pair == frozenset((_erms_station_name(a), _erms_station_name(b)))
               for a, b in ERMS_REDUNDANCY_EXCLUDED_PAIRS)


def normalize_erms_weight_sets(weight_sets=None, include_j3=True):
    """Validate and normalise objective weights so robustness scores are comparable."""
    raw_sets = weight_sets if isinstance(weight_sets, list) else []
    if not raw_sets:
        raw_sets = [{"name": "Primary", "alpha": 0.50, "beta": 0.40, "gamma": 0.10}]
    out = []
    for index, raw in enumerate(raw_sets[:10], 1):
        row = raw if isinstance(raw, dict) else {}
        try:
            alpha = max(float(row.get("alpha", row.get("j1", 0.50))), 0.0)
            beta = max(float(row.get("beta", row.get("j2", 0.40))), 0.0)
            gamma = (max(float(row.get("gamma", row.get("j3", 0.10))), 0.0)
                     if include_j3 else 0.0)
            coverage_radius_km = min(1000.0, max(1.0, float(
                row.get("coverage_radius_km", row.get("distance_coverage", 100.0)))))
        except (TypeError, ValueError):
            continue
        total = alpha + beta + gamma
        if total <= 0:
            continue
        out.append({"name": str(row.get("name") or f"Weight set {index}")[:60],
                    "alpha": alpha / total, "beta": beta / total,
                    "gamma": gamma / total if include_j3 else 0.0,
                    "include_j3": bool(include_j3),
                    "input_alpha": alpha, "input_beta": beta,
                    "input_gamma": max(float(row.get("gamma", row.get("j3", 0.0)) or 0.0), 0.0),
                    "coverage_radius_km": coverage_radius_km})
    if not out:
        return normalize_erms_weight_sets(None, include_j3)
    return out


def evaluate_erms_layout(stations_pts, districts, centroids, RI,
                         reached_scenarios, R_c=100.0, d_min=100.0,
                         alpha=0.50, beta=0.40, gamma=0.10,
                         station_names=None):
    """Risk-based ERMS objective from the shared workflow document.

    J1 is captured total risk, J2 is scenario detection rate and J3 penalises
    station pairs closer than d_min. Existing and proposed stations are always
    evaluated together in ``stations_pts``.
    """
    M = len(districts)
    RIsum = sum(RI) or 1.0
    station_dist = _haversine_distance_matrix(centroids, stations_pts)
    cov = (np.any(station_dist <= R_c, axis=1) if len(stations_pts)
           else np.zeros(M, dtype=bool))
    J1 = sum(RI[i] for i in range(M) if cov[i]) / RIsum
    Ns = len(reached_scenarios)
    if Ns:
        J2 = sum(1 for reached in reached_scenarios
                 if any(0 <= di < M and cov[di] for di in reached)) / Ns
    else:
        J2 = 0.0
    station_pairs = _haversine_distance_matrix(stations_pts, stations_pts)
    names = list(station_names or [""] * len(stations_pts))
    penalties = [max(0.0, (d_min - station_pairs[a, b]) / d_min)
                 for a in range(len(stations_pts))
                 for b in range(a + 1, len(stations_pts))
                 if not _erms_pair_is_excluded(
                     names[a] if a < len(names) else "",
                     names[b] if b < len(names) else "")]
    # Bounded cumulative proximity penalty. Unlike the former mean-over-all-
    # pairs formula, adding a distant detector cannot dilute an existing close
    # pair and create an artificial gain in J.
    J3 = (1.0 - float(np.prod(1.0 - np.clip(penalties, 0.0, 1.0)))
          if penalties else 0.0)
    J = alpha * J1 + beta * J2 - gamma * J3
    return {"J": J, "J1": J1, "J2": J2, "J3": J3,
            "covered": sum(1 for c in cov if c)}


def _optimize_erms_greedy_legacy(districts, RI, centroids, reached_scenarios, existing,
                                 j_target=0.80, max_new=20, R_c=100.0, d_min=100.0,
                                 alpha=0.50, beta=0.40, gamma=0.10,
                                 eligible=None, min_marginal_gain=0.005):
    """Add ERMS candidates by largest marginal gain until J reaches its target.

    The complete existing ERMS network is the baseline. Candidate locations are
    district representative points. Only districts with a positive thresholded
    plume-passage frequency are eligible. Every selected candidate must cover at
    least one previously uncovered eligible district and improve J by at least
    ``min_marginal_gain``. ``max_new`` is a safety cap for an unattainable target.
    """
    M = len(districts)
    j_target = max(0.0, min(float(j_target), alpha + beta))
    max_new = max(0, int(max_new))
    ex_pts = [(e["lat"], e["lon"]) for e in existing]
    risk = np.zeros(M, dtype=float)
    source_risk = np.asarray(RI, dtype=float).ravel()
    risk[:min(M, len(source_risk))] = source_risk[:M]
    if eligible is None:
        eligible_mask = risk > 0.0
    else:
        eligible_mask = np.zeros(M, dtype=bool)
        source_eligible = np.asarray(eligible, dtype=bool).ravel()
        eligible_mask[:min(M, len(source_eligible))] = source_eligible[:M]
    # Population alone must never make an unexposed district applicable to RI.
    risk[~eligible_mask] = 0.0
    risk_sum = float(np.sum(risk)) or 1.0
    min_marginal_gain = max(0.0, float(min_marginal_gain))

    # Precompute all spatial relationships once. The former implementation
    # repeated these Haversine loops for every candidate at every iteration.
    candidate_dist = _haversine_distance_matrix(centroids, centroids)
    candidate_cover = candidate_dist <= float(R_c)
    district_existing = _haversine_distance_matrix(centroids, ex_pts)
    covered = (np.any(district_existing <= float(R_c), axis=1) if ex_pts
               else np.zeros(M, dtype=bool))

    n_scenarios = len(reached_scenarios)
    scenario_matrix = np.zeros((n_scenarios, M), dtype=bool)
    for si, reached in enumerate(reached_scenarios):
        idx = [int(di) for di in reached if 0 <= int(di) < M]
        if idx:
            scenario_matrix[si, idx] = True
    detected = (np.any(scenario_matrix[:, covered], axis=1)
                if n_scenarios and np.any(covered)
                else np.zeros(n_scenarios, dtype=bool))
    candidate_detect = ((candidate_cover.astype(np.int16) @
                         scenario_matrix.T.astype(np.int16)) > 0
                        if n_scenarios else np.zeros((M, 0), dtype=bool))

    ex_dist = _haversine_distance_matrix(ex_pts, ex_pts)
    ex_penalty = np.maximum(0.0, (float(d_min) - ex_dist) / float(d_min))
    penalty_sum = float(np.sum(np.triu(ex_penalty, 1))) if ex_pts else 0.0
    cand_ex_dist = _haversine_distance_matrix(centroids, ex_pts)
    cand_ex_penalty = np.maximum(0.0, (float(d_min) - cand_ex_dist) / float(d_min))
    cand_ex_sum = np.sum(cand_ex_penalty, axis=1) if ex_pts else np.zeros(M)
    cand_pair_penalty = np.maximum(0.0, (float(d_min) - candidate_dist) / float(d_min))

    def metrics(cov, det, pair_penalty_sum, n_stations):
        J1 = float(np.dot(cov.astype(float), risk) / risk_sum)
        J2 = float(np.mean(det)) if n_scenarios else 0.0
        n_pairs = n_stations * (n_stations - 1) // 2
        J3 = float(pair_penalty_sum / n_pairs) if n_pairs else 0.0
        return {"J": float(alpha * J1 + beta * J2 - gamma * J3),
                "J1": J1, "J2": J2, "J3": J3,
                "covered": int(np.sum(np.logical_and(cov, eligible_mask)))}

    sel = []; selected = []
    before = metrics(covered, detected, penalty_sum, len(ex_pts))
    trace = [{"n_new": 0, "n_detectors": len(ex_pts), "district": "Existing network",
              "marginal_dJ": 0.0, **before}]
    stop_reason = "target already met by existing network" if before["J"] >= j_target else "max cap reached"
    for _k in range(min(max_new, M)):
        cur = metrics(covered, detected, penalty_sum, len(ex_pts) + len(sel))
        if cur["J"] >= j_target:
            stop_reason = "target J reached"
            break
        Jcur = cur["J"]; prev_cov = cur["covered"]
        remaining = np.asarray([ci for ci in range(M)
                                if eligible_mask[ci] and ci not in sel], dtype=int)
        if not len(remaining):
            stop_reason = "no frequency-positive candidate remains"
            break
        # Do not add a detector merely because population or the averaged J3
        # penalty makes it look attractive. It must add real plume-risk coverage.
        adds_eligible_coverage = np.any(
            np.logical_and(candidate_cover[remaining],
                           np.logical_and(~covered, eligible_mask)[None, :]), axis=1)
        remaining = remaining[adds_eligible_coverage]
        if not len(remaining):
            stop_reason = "no candidate adds new frequency-positive coverage"
            break
        option_cov = np.logical_or(covered[None, :], candidate_cover[remaining])
        J1 = option_cov.astype(float) @ risk / risk_sum
        if n_scenarios:
            option_det = np.logical_or(detected[None, :], candidate_detect[remaining])
            J2 = np.mean(option_det, axis=1)
        else:
            option_det = np.zeros((len(remaining), 0), dtype=bool)
            J2 = np.zeros(len(remaining))
        pair_add = cand_ex_sum[remaining].astype(float)
        if sel:
            pair_add += np.sum(cand_pair_penalty[np.ix_(remaining, np.asarray(sel))], axis=1)
        n_after = len(ex_pts) + len(sel) + 1
        n_pairs_after = n_after * (n_after - 1) // 2
        J3 = ((penalty_sum + pair_add) / n_pairs_after
              if n_pairs_after else np.zeros(len(remaining)))
        option_J = alpha * J1 + beta * J2 - gamma * J3
        pos = int(np.argmax(option_J)); best = int(remaining[pos])
        best_gain = float(option_J[pos] - Jcur)
        best_m = {"J": float(option_J[pos]), "J1": float(J1[pos]),
                  "J2": float(J2[pos]), "J3": float(J3[pos]),
                  "covered": int(np.sum(option_cov[pos]))}
        if best is None or best_gain < min_marginal_gain:
            stop_reason = ("marginal objective gain below minimum "
                           f"({min_marginal_gain:g})")
            break
        sel.append(best)
        covered = option_cov[pos]
        detected = option_det[pos] if n_scenarios else detected
        penalty_sum += float(pair_add[pos])
        selected.append({"di": best, "name": districts[best]["name"],
                         "state": districts[best]["state"],
                         "lat": round(centroids[best][0], 4),
                         "lon": round(centroids[best][1], 4),
                         "gain": round(best_gain, 6),
                         "new_covered": best_m["covered"] - prev_cov, **best_m})
        trace.append({"n_new": len(sel), "n_detectors": len(ex_pts) + len(sel),
                      "district": districts[best]["name"],
                      "marginal_dJ": best_gain, **best_m})
    after = metrics(covered, detected, penalty_sum, len(ex_pts) + len(sel))
    if after["J"] >= j_target:
        stop_reason = "target already met by existing network" if not selected else "target J reached"
    return {"selected": selected, "before": before, "after": after,
            "j_target": j_target, "max_new": max_new,
            "target_reached": bool(after["J"] >= j_target),
            "n_added": len(selected), "stop_reason": stop_reason,
            "trace": trace, "n_existing": len(ex_pts),
            "n_eligible": int(np.sum(eligible_mask)),
            "eligibility_rule": "thresholded plume-passage frequency > 0",
            "min_marginal_gain": min_marginal_gain,
            "efficiency": {"distance_matrices_precomputed": True,
                           "candidate_evaluations": sum(max(M - i, 0)
                                                        for i in range(len(selected))),
                           "district_candidates": M,
                           "eligible_candidates": int(np.sum(eligible_mask))},
            "weights": {"alpha": alpha, "beta": beta, "gamma": gamma,
                        "R_c": R_c, "d_min": d_min}}


ERMS_STRATEGIES = {
    "existing_add": "Retain existing ERMS + add",
    "de_novo": "De novo design (ignore existing layout)",
    "simulated_annealing": "Simulated annealing (existing locked + joint additions)",
    "mclp_exchange": "Risk-weighted MCLP + local exchange",
}


def _erms_cumulative_redundancy(penalties):
    """Bounded monotone J3: a zero-distance pair contributes one, distant pairs zero."""
    values = np.asarray(penalties, dtype=float).ravel()
    values = values[np.isfinite(values) & (values > 0.0)]
    if not values.size:
        return 0.0
    return float(1.0 - np.prod(1.0 - np.clip(values, 0.0, 1.0)))


def _prepare_erms_problem(districts, RI, centroids, reached_scenarios, existing,
                          eligible, R_c, d_min, alpha, beta, gamma):
    """Precompute spatial/scenario matrices shared by every placement strategy."""
    M = len(districts)
    risk = np.zeros(M, dtype=float)
    raw_risk = np.asarray(RI if RI is not None else [], dtype=float).ravel()
    risk[:min(M, raw_risk.size)] = raw_risk[:M]
    if eligible is None:
        eligible_mask = risk > 0.0
    else:
        eligible_mask = np.zeros(M, dtype=bool)
        raw_eligible = np.asarray(eligible, dtype=bool).ravel()
        eligible_mask[:min(M, raw_eligible.size)] = raw_eligible[:M]
    risk[~eligible_mask] = 0.0
    candidates = np.flatnonzero(eligible_mask).astype(int)
    points = np.asarray(centroids, dtype=float).reshape((-1, 2))
    existing_points = np.asarray(
        [(float(row["lat"]), float(row["lon"])) for row in (existing or [])],
        dtype=float).reshape((-1, 2))
    existing_names = [str(row.get("name") or f"ERMS {i + 1}")
                      for i, row in enumerate(existing or [])]
    district_candidate_dist = _haversine_distance_matrix(points, points)
    candidate_cover = district_candidate_dist <= float(R_c)
    district_existing_dist = _haversine_distance_matrix(points, existing_points)
    existing_cover = (np.any(district_existing_dist <= float(R_c), axis=1)
                      if len(existing_points) else np.zeros(M, dtype=bool))
    scenario_matrix = np.zeros((len(reached_scenarios), M), dtype=bool)
    for si, reached in enumerate(reached_scenarios):
        indices = [int(di) for di in reached if 0 <= int(di) < M]
        if indices:
            scenario_matrix[si, indices] = True
    candidate_detect = ((candidate_cover.astype(np.int16) @
                         scenario_matrix.T.astype(np.int16)) > 0
                        if len(scenario_matrix) else np.zeros((M, 0), dtype=bool))
    existing_dist = _haversine_distance_matrix(existing_points, existing_points)
    excluded_existing_pairs = []
    existing_penalties = []
    for a in range(len(existing_points)):
        for b in range(a + 1, len(existing_points)):
            if _erms_pair_is_excluded(existing_names[a], existing_names[b]):
                excluded_existing_pairs.append([existing_names[a], existing_names[b]])
                continue
            existing_penalties.append(
                max(0.0, (float(d_min) - existing_dist[a, b]) / float(d_min)))
    candidate_existing_dist = _haversine_distance_matrix(points, existing_points)
    candidate_existing_penalty = np.maximum(
        0.0, (float(d_min) - candidate_existing_dist) / float(d_min))
    candidate_pair_penalty = np.maximum(
        0.0, (float(d_min) - district_candidate_dist) / float(d_min))
    np.fill_diagonal(candidate_pair_penalty, 0.0)
    return {"districts": districts, "M": M, "risk": risk,
            "risk_sum": float(np.sum(risk)) or 1.0,
            "eligible": eligible_mask, "candidates": candidates,
            "candidate_cover": candidate_cover, "existing_cover": existing_cover,
            "scenario_matrix": scenario_matrix, "candidate_detect": candidate_detect,
            "existing_penalties": existing_penalties,
            "candidate_existing_penalty": candidate_existing_penalty,
            "candidate_pair_penalty": candidate_pair_penalty,
            "n_existing": len(existing_points), "R_c": float(R_c),
            "d_min": float(d_min), "alpha": float(alpha), "beta": float(beta),
            "gamma": float(gamma), "existing_names": existing_names,
            "excluded_redundancy_pairs": excluded_existing_pairs}


def _erms_problem_metrics(problem, selected, lock_existing):
    """Evaluate one candidate-index layout using the common objective."""
    selected = sorted({int(index) for index in selected})
    covered = (problem["existing_cover"].copy() if lock_existing
               else np.zeros(problem["M"], dtype=bool))
    if selected:
        covered |= np.any(problem["candidate_cover"][selected], axis=0)
    J1 = float(np.dot(covered.astype(float), problem["risk"]) /
               problem["risk_sum"])
    if len(problem["scenario_matrix"]):
        detected = np.any(problem["scenario_matrix"][:, covered], axis=1) \
            if np.any(covered) else np.zeros(len(problem["scenario_matrix"]), dtype=bool)
        J2 = float(np.mean(detected))
    else:
        J2 = 0.0
    penalties = list(problem["existing_penalties"]) if lock_existing else []
    if selected and lock_existing and problem["n_existing"]:
        penalties.extend(problem["candidate_existing_penalty"][selected].ravel().tolist())
    for position, left in enumerate(selected):
        for right in selected[position + 1:]:
            penalties.append(float(problem["candidate_pair_penalty"][left, right]))
    J3 = _erms_cumulative_redundancy(penalties)
    J = problem["alpha"] * J1 + problem["beta"] * J2 - problem["gamma"] * J3
    return {"J": float(J), "J1": J1, "J2": J2, "J3": J3,
            "covered": int(np.sum(covered & problem["eligible"])),
            "n_detectors": ((problem["n_existing"] if lock_existing else 0) +
                            len(selected))}


def _erms_candidate_row(problem, index, metrics, gain=None, new_covered=None):
    district = problem["districts"][int(index)]
    # Candidate coordinates are the district representative points used to
    # build candidate_cover; retained separately by the caller below.
    return {"di": int(index), "name": district["name"], "state": district["state"],
            "gain": (round(float(gain), 6) if gain is not None else None),
            "new_covered": new_covered, **metrics}


def optimize_erms_strategy(districts, RI, centroids, reached_scenarios, existing,
                           strategy="existing_add", j_target=0.80, max_new=20,
                           R_c=100.0, d_min=100.0, alpha=0.50, beta=0.40,
                           gamma=0.10, eligible=None, min_marginal_gain=0.005,
                           random_seed=20260730, include_j3=True):
    """Optimize an ERMS layout using one of four comparable strategies.

    All strategies share the exact same risk, detection and monotone redundancy
    evaluator. ``max_new`` is an addition cap when existing sites are locked and
    a total-site cap for de-novo/MCLP designs.
    """
    strategy = strategy if strategy in ERMS_STRATEGIES else "existing_add"
    weight = normalize_erms_weight_sets(
        [{"name": "Selected", "alpha": alpha, "beta": beta, "gamma": gamma}],
        include_j3=include_j3)[0]
    alpha, beta, gamma = weight["alpha"], weight["beta"], weight["gamma"]
    j_target = max(0.0, min(float(j_target), float(alpha + beta)))
    max_new = max(0, int(max_new)); min_marginal_gain = max(0.0, float(min_marginal_gain))
    problem = _prepare_erms_problem(
        districts, RI, centroids, reached_scenarios, existing, eligible,
        R_c, d_min, alpha, beta, gamma)
    problem["centroids"] = [tuple(map(float, point)) for point in centroids]
    before = _erms_problem_metrics(problem, [], True)
    lock_existing = strategy in ("existing_add", "simulated_annealing")
    start = _erms_problem_metrics(problem, [], lock_existing)
    trace_label = "Existing network" if lock_existing else "Empty de novo design"
    trace = [{"n_new": 0, "district": trace_label, "marginal_dJ": 0.0, **start}]
    selected = []
    stop_reason = "strategy evaluates the existing network without modification"
    evaluations = 1

    candidates = [int(value) for value in problem["candidates"]]

    def greedy_add(current):
        nonlocal evaluations
        current_metrics = _erms_problem_metrics(problem, current, lock_existing)
        best_index = None; best_metrics = None
        for candidate in candidates:
            if candidate in current:
                continue
            trial = current + [candidate]
            metrics = _erms_problem_metrics(problem, trial, lock_existing)
            evaluations += 1
            if (best_metrics is None or metrics["J"] > best_metrics["J"] + 1e-12 or
                    (abs(metrics["J"] - best_metrics["J"]) <= 1e-12 and
                     problem["risk"][candidate] > problem["risk"][best_index])):
                best_index, best_metrics = candidate, metrics
        return best_index, best_metrics, current_metrics

    if start["J"] >= j_target:
        stop_reason = "target already met by existing network"
    elif not candidates:
        stop_reason = "no frequency-positive candidate exists"
    elif strategy in ("existing_add", "de_novo"):
        stop_reason = "site cap reached"
        for _step in range(min(max_new, len(candidates))):
            candidate, metrics, current = greedy_add(selected)
            if candidate is None:
                stop_reason = "no candidate remains"
                break
            gain = metrics["J"] - current["J"]
            if gain < min_marginal_gain:
                stop_reason = f"marginal objective gain below minimum ({min_marginal_gain:g})"
                break
            selected.append(candidate)
            trace.append({"n_new": len(selected), "district": districts[candidate]["name"],
                          "marginal_dJ": float(gain), **metrics})
            if metrics["J"] >= j_target:
                stop_reason = "target J reached"
                break
    elif strategy == "simulated_annealing":
        rng = np.random.default_rng(int(random_seed))
        stop_reason = "addition cap reached"
        for _step in range(min(max_new, len(candidates))):
            candidate, initial_metrics, current = greedy_add(selected)
            if candidate is None or initial_metrics["J"] - current["J"] < min_marginal_gain:
                stop_reason = f"marginal objective gain below minimum ({min_marginal_gain:g})"
                break
            state = selected + [candidate]; state_metrics = initial_metrics
            best_state = list(state); best_metrics = dict(state_metrics)
            temperature = max(0.02, abs(state_metrics["J"]) * 0.08)
            iterations = max(600, min(2500, 25 * max(len(candidates), 1)))
            for _iteration in range(iterations):
                outside = [value for value in candidates if value not in state]
                if not outside:
                    break
                position = int(rng.integers(0, len(state)))
                neighbour = list(state)
                neighbour[position] = int(outside[int(rng.integers(0, len(outside)))])
                neighbour_metrics = _erms_problem_metrics(problem, neighbour, True)
                evaluations += 1
                delta = neighbour_metrics["J"] - state_metrics["J"]
                if delta >= 0.0 or rng.random() < math.exp(delta / max(temperature, 1e-12)):
                    state, state_metrics = neighbour, neighbour_metrics
                if state_metrics["J"] > best_metrics["J"] + 1e-12:
                    best_state, best_metrics = list(state), dict(state_metrics)
                temperature *= 0.995
            selected = best_state
            gain = best_metrics["J"] - current["J"]
            trace.append({"n_new": len(selected), "district": f"Annealed {len(selected)}-site set",
                          "marginal_dJ": float(gain), **best_metrics})
            if best_metrics["J"] >= j_target:
                stop_reason = "target J reached"
                break
    else:  # risk-weighted maximal covering location + Teitz-Bart-style exchange
        stop_reason = "de novo site cap reached"
        for _step in range(min(max_new, len(candidates))):
            previous_selected = list(selected)
            candidate, metrics, current = greedy_add(selected)
            if candidate is None:
                stop_reason = "no candidate remains"
                break
            selected.append(candidate); best_metrics = metrics
            # Local one-for-one exchanges repair myopic greedy choices while
            # preserving the current number of facilities p.
            for _pass in range(4):
                best_swap = None
                outside = [value for value in candidates if value not in selected]
                for position in range(len(selected)):
                    for replacement in outside:
                        trial = list(selected); trial[position] = replacement
                        trial_metrics = _erms_problem_metrics(problem, trial, False)
                        evaluations += 1
                        if trial_metrics["J"] > best_metrics["J"] + 1e-10:
                            best_swap = (position, replacement, trial_metrics)
                            best_metrics = trial_metrics
                if best_swap is None:
                    break
                selected[best_swap[0]] = best_swap[1]
            previous_J = trace[-1]["J"]
            gain = best_metrics["J"] - previous_J
            if gain < min_marginal_gain:
                selected = previous_selected
                stop_reason = f"marginal objective gain below minimum ({min_marginal_gain:g})"
                break
            trace.append({"n_new": len(selected),
                          "district": f"MCLP exchange {len(selected)}-site set",
                          "marginal_dJ": float(gain), **best_metrics})
            if best_metrics["J"] >= j_target:
                stop_reason = "target J reached"
                break
    after = _erms_problem_metrics(problem, selected, lock_existing)

    selected_rows = []
    previous_layout = []
    for index in selected:
        prior = _erms_problem_metrics(problem, previous_layout, lock_existing)
        previous_layout.append(index)
        current = _erms_problem_metrics(problem, previous_layout, lock_existing)
        lat, lon = problem["centroids"][index]
        row = _erms_candidate_row(
            problem, index, current, current["J"] - prior["J"],
            current["covered"] - prior["covered"])
        row["lat"] = round(lat, 4); row["lon"] = round(lon, 4)
        selected_rows.append(row)
    return {"selected": selected_rows, "before": before, "design_start": start,
            "after": after, "strategy": strategy,
            "strategy_label": ERMS_STRATEGIES[strategy],
            "j_target": j_target, "max_new": max_new,
            "limit_meaning": ("maximum additions" if lock_existing
                              else "maximum total sites in the redesigned layout"),
            "target_reached": bool(after["J"] >= j_target),
            "n_added": len(selected_rows), "n_selected": len(selected_rows),
            "n_existing": problem["n_existing"],
            "n_locked_existing": problem["n_existing"] if lock_existing else 0,
            "final_detector_count": after["n_detectors"],
            "stop_reason": stop_reason, "trace": trace,
            "n_eligible": int(np.sum(problem["eligible"])),
            "eligibility_rule": "candidate district thresholded plume-passage frequency > 0",
            "min_marginal_gain": min_marginal_gain,
            "objective_logic": ("common evaluator; J3 disabled"
                                if not include_j3 else
                                "common evaluator; monotone bounded cumulative proximity penalty"),
            "research_basis": ("Church-ReVelle risk-weighted maximal covering location with local exchange"
                               if strategy == "mclp_exchange" else
                               "Kirkpatrick-Gelatt-Vecchi simulated annealing"
                               if strategy == "simulated_annealing" else None),
            "efficiency": {"distance_matrices_precomputed": True,
                           "candidate_evaluations": evaluations,
                           "district_candidates": problem["M"],
                           "eligible_candidates": len(problem["candidates"]),
                           "random_seed": int(random_seed)},
            "weights": {"alpha": alpha, "beta": beta, "gamma": gamma,
                        "R_c": R_c, "d_min": d_min,
                        "include_j3": bool(include_j3),
                        "J3": ("disabled" if not include_j3 else
                               "1 - product(1 - pair_proximity_penalty)"),
                        "excluded_redundancy_pairs":
                            problem.get("excluded_redundancy_pairs", [])}}


def optimize_erms_greedy(districts, RI, centroids, reached_scenarios, existing,
                         j_target=0.80, max_new=20, R_c=100.0, d_min=100.0,
                         alpha=0.50, beta=0.40, gamma=0.10,
                         eligible=None, min_marginal_gain=0.005):
    """Backward-compatible entry point using the corrected common evaluator."""
    return optimize_erms_strategy(
        districts, RI, centroids, reached_scenarios, existing,
        strategy="existing_add", j_target=j_target, max_new=max_new,
        R_c=R_c, d_min=d_min, alpha=alpha, beta=beta, gamma=gamma,
        eligible=eligible, min_marginal_gain=min_marginal_gain)


def evaluate_stored_erms_layout(districts, RI, centroids, reached_scenarios,
                                existing, stored_layout):
    """Evaluate a persisted detector layout on the current dispersion risk field.

    No candidate-location search is performed. Stored stations are added in their
    persisted order solely to produce an auditable incremental-performance trace.
    """
    stations = list(stored_layout.get("stations") or [])
    weights = stored_layout.get("weights") or {}
    alpha = float(weights.get("alpha", .5)); beta = float(weights.get("beta", .4))
    include_j3 = bool(stored_layout.get("include_j3", True))
    gamma = float(weights.get("gamma", .1)) if include_j3 else 0.0
    total = alpha + beta + gamma
    if total <= 0:
        alpha, beta, gamma, total = .5, .4, (.1 if include_j3 else 0.0), (1.0 if include_j3 else .9)
    alpha, beta, gamma = alpha / total, beta / total, gamma / total
    R_c = float(stored_layout.get("coverage_radius_km", 100.0))
    d_min = float(stored_layout.get("d_min_km", 100.0))
    existing_pts = [(float(row["lat"]), float(row["lon"])) for row in existing]
    existing_names = [str(row.get("name") or "Existing ERMS") for row in existing]
    stored_pts = [(float(row["lat"]), float(row["lon"])) for row in stations]
    stored_names = [str(row.get("name") or "Stored ERMS") for row in stations]
    common = dict(districts=districts, centroids=centroids, RI=RI,
                  reached_scenarios=reached_scenarios, R_c=R_c, d_min=d_min,
                  alpha=alpha, beta=beta, gamma=gamma)
    def evaluate(points, names):
        metrics = evaluate_erms_layout(points, station_names=names, **common)
        metrics["n_detectors"] = len(points)
        return metrics
    before = evaluate(existing_pts, existing_names)
    lock_existing = bool(stored_layout.get("lock_existing"))
    base_pts = list(existing_pts) if lock_existing else []
    base_names = list(existing_names) if lock_existing else []
    design_start = evaluate(base_pts, base_names)
    selected_rows = []; trace = [{"n_new": 0, "district": "Stored-layout baseline",
                                  "marginal_dJ": 0.0, **design_start}]
    current_pts = list(base_pts); current_names = list(base_names); previous = design_start
    for order, station in enumerate(stations, 1):
        current_pts.append(stored_pts[order - 1]); current_names.append(stored_names[order - 1])
        metrics = evaluate(current_pts, current_names)
        # Link the saved point back to the current GADM district for current-run
        # frequency/dose/population attribution. Prefer its saved district name.
        matches = [index for index, district in enumerate(districts)
                   if str(district.get("name") or "").casefold() ==
                      str(station.get("name") or "").casefold() and
                      (not station.get("state") or str(district.get("state") or "").casefold() ==
                       str(station.get("state") or "").casefold())]
        if matches:
            di = matches[0]
        else:
            di = min(range(len(centroids)), key=lambda index: RD.haversine_km(
                float(station["lat"]), float(station["lon"]),
                float(centroids[index][0]), float(centroids[index][1])))
        selected_rows.append({
            "di": int(di), "name": stored_names[order - 1],
            "state": str(station.get("state") or districts[di].get("state") or ""),
            "lat": round(float(station["lat"]), 4),
            "lon": round(float(station["lon"]), 4),
            "gain": round(float(metrics["J"] - previous["J"]), 6),
            "new_covered": int(metrics["covered"] - previous["covered"]), **metrics})
        trace.append({"n_new": order, "district": stored_names[order - 1],
                      "marginal_dJ": float(metrics["J"] - previous["J"]), **metrics})
        previous = metrics
    after = previous
    layout_name = str(stored_layout.get("name") or stored_layout.get("id") or "Stored ERMS")
    return {"selected": selected_rows, "before": before, "design_start": design_start,
            "after": after, "strategy": "stored_layout",
            "strategy_label": f"Stored ERMS layout — {layout_name}",
            "j_target": None, "max_new": len(stations),
            "limit_meaning": "fixed stored station count; optimization skipped",
            "target_reached": None, "n_added": len(stations),
            "n_selected": len(stations), "n_existing": len(existing),
            "n_locked_existing": len(existing) if lock_existing else 0,
            "final_detector_count": after["n_detectors"],
            "stop_reason": "stored layout evaluated; detector-location optimization skipped",
            "trace": trace, "reused_stored_layout": True,
            "stored_layout_id": stored_layout.get("id"),
            "stored_layout_name": layout_name,
            "weights": {"alpha": alpha, "beta": beta, "gamma": gamma,
                        "R_c": R_c, "d_min": d_min, "include_j3": include_j3,
                        "J3": "disabled" if not include_j3 else "bounded proximity penalty",
                        "excluded_redundancy_pairs": [list(pair)
                            for pair in ERMS_REDUNDANCY_EXCLUDED_PAIRS]}}


def analyse_erms_weight_robustness(
        districts, RI, centroids, reached_scenarios, existing, weight_sets,
        include_j3=True, strategy="existing_add", j_target=0.80, max_new=20,
        R_c=100.0, d_min=100.0, eligible=None, min_marginal_gain=0.005,
        primary_opt=None):
    """Repeat one placement strategy over normalised J-weight combinations."""
    weights = normalize_erms_weight_sets(weight_sets, include_j3=include_j3)
    rows = []; layouts = []; site_votes = {}
    for index, weight in enumerate(weights):
        coverage_radius_km = float(weight.get("coverage_radius_km", R_c))
        if index == 0 and primary_opt is not None:
            opt = primary_opt
        else:
            opt = optimize_erms_strategy(
                districts, RI, centroids, reached_scenarios, existing,
                strategy=strategy, j_target=j_target, max_new=max_new,
                R_c=coverage_radius_km, d_min=d_min, alpha=weight["alpha"],
                beta=weight["beta"], gamma=weight["gamma"],
                eligible=eligible, min_marginal_gain=min_marginal_gain,
                include_j3=include_j3)
        selected_details = []
        layout_keys = set()
        for order, selected in enumerate(opt.get("selected", []), 1):
            site_key = (f"district:{int(selected['di'])}"
                        if selected.get("di") is not None
                        else f"name:{str(selected.get('name') or '')}")
            layout_keys.add(site_key)
            detail = {
                "order": order, "di": selected.get("di"),
                "name": str(selected.get("name") or ""),
                "state": str(selected.get("state") or ""),
                "lat": selected.get("lat"), "lon": selected.get("lon"),
                "risk_index": (float(RI[int(selected["di"])])
                               if selected.get("di") is not None else None),
                "marginal_dJ": selected.get("gain"),
                "new_covered": selected.get("new_covered"),
                "covered": selected.get("covered"),
                "J": selected.get("J"), "J1": selected.get("J1"),
                "J2": selected.get("J2"), "J3": selected.get("J3")}
            selected_details.append(detail)
            vote = site_votes.setdefault(site_key, {
                "site": detail["name"], "state": detail["state"],
                "lat": detail["lat"], "lon": detail["lon"],
                "risk_index": detail["risk_index"],
                "orders": [], "gains": [], "selected_by": []})
            vote["orders"].append(order)
            if detail["marginal_dJ"] is not None:
                vote["gains"].append(float(detail["marginal_dJ"]))
            vote["selected_by"].append(weight["name"])
        sites = [detail["name"] for detail in selected_details]
        layouts.append(layout_keys)
        after = opt.get("after", {})
        rows.append({
            "no": index + 1, "name": weight["name"],
            "alpha": weight["alpha"], "beta": weight["beta"],
            "gamma": weight["gamma"], "include_j3": bool(include_j3),
            "coverage_radius_km": coverage_radius_km,
            "J": after.get("J"), "J1": after.get("J1"),
            "J2": after.get("J2"), "J3": after.get("J3"),
            "covered": after.get("covered"),
            "n_detectors": after.get("n_detectors"),
            "n_selected": len(sites), "selected_sites": sites,
            "selected_details": selected_details,
            "target_reached": bool(opt.get("target_reached")),
            "stop_reason": opt.get("stop_reason")})
    pairwise = []
    for left in range(len(layouts)):
        for right in range(left + 1, len(layouts)):
            union = layouts[left] | layouts[right]
            score = (len(layouts[left] & layouts[right]) / len(union)
                     if union else 1.0)
            pairwise.append({"weight_a": rows[left]["name"],
                             "weight_b": rows[right]["name"],
                             "jaccard": float(score)})
    site_stability = []
    for site_key, vote in site_votes.items():
        count = len(vote["selected_by"])
        site_stability.append({
            "site_id": site_key, "site": vote["site"], "state": vote["state"],
            "lat": vote["lat"], "lon": vote["lon"],
            "risk_index": vote["risk_index"],
            "selected_count": count, "n_weight_sets": len(layouts),
            "selection_frequency": count / max(len(layouts), 1),
            "mean_selection_order": float(np.mean(vote["orders"])),
            "mean_marginal_dJ": (float(np.mean(vote["gains"]))
                                  if vote["gains"] else None),
            "selected_by": list(vote["selected_by"])})
    # Treat a nearby site selected by another weight set as spatial support for
    # this candidate. This prevents a small district-centroid shift from being
    # interpreted as complete disagreement between configurations.
    consensus_exclusion_km = float(d_min)
    for site in site_stability:
        spatial_selected_by = []; nearby_variants = set(); spatial_orders = []
        for config in rows:
            nearby = []
            for detail in config.get("selected_details") or []:
                distance = RD.haversine_km(
                    float(site["lat"]), float(site["lon"]),
                    float(detail["lat"]), float(detail["lon"]))
                if distance <= consensus_exclusion_km:
                    nearby.append((distance, int(detail.get("order") or 999), detail))
            if nearby:
                nearby.sort(key=lambda item: (item[0], item[1]))
                representative = nearby[0][2]
                spatial_selected_by.append(config["name"])
                spatial_orders.append(int(representative.get("order") or 999))
                nearby_variants.update(str(item[2].get("name") or "") for item in nearby)
        spatial_count = len(spatial_selected_by)
        site["spatial_selected_count"] = spatial_count
        site["spatial_selection_frequency"] = spatial_count / max(len(rows), 1)
        site["spatial_selected_by"] = spatial_selected_by
        site["spatial_mean_selection_order"] = (
            float(np.mean(spatial_orders)) if spatial_orders else None)
        site["nearby_variants"] = sorted(name for name in nearby_variants if name)
        if spatial_count == len(rows):
            site["consistency_class"] = "unanimous spatial consensus"
        elif len(rows) > 1 and spatial_count >= len(rows) - 1:
            site["consistency_class"] = "near consensus (missing from at most one set)"
        elif spatial_count >= int(math.ceil(len(rows) / 2.0)):
            site["consistency_class"] = "majority-supported"
        else:
            site["consistency_class"] = "weight-sensitive"
    site_stability.sort(key=lambda row: (-row["spatial_selection_frequency"],
                                         -row["selection_frequency"],
                                         row["spatial_mean_selection_order"] or 999.0,
                                         row["mean_selection_order"],
                                         -(row["mean_marginal_dJ"] or 0.0),
                                         -(row["risk_index"] or 0.0), row["site"]))
    selected_counts = [int(row["n_selected"]) for row in rows]
    consensus_target_size = (int(math.floor(float(np.median(selected_counts)) + 0.5))
                             if selected_counts else 0)
    consensus_coverage_radius_km = (float(np.median([
        float(row["coverage_radius_km"]) for row in rows])) if rows else float(R_c))
    consensus_suggestions = []
    remaining = list(site_stability)
    while remaining and len(consensus_suggestions) < consensus_target_size:
        # Select exactly one best-supported point, freeze it, then remove every
        # alternative inside d_min before choosing the next detector.
        site = remaining[0]
        suppressed = []
        survivors = []
        for candidate in remaining[1:]:
            distance = RD.haversine_km(
                float(site["lat"]), float(site["lon"]),
                float(candidate["lat"]), float(candidate["lon"]))
            if distance <= consensus_exclusion_km:
                suppressed.append({"site": candidate["site"],
                                   "distance_km": round(float(distance), 2)})
            else:
                survivors.append(candidate)
        nearest_prior = min((RD.haversine_km(
            float(site["lat"]), float(site["lon"]),
            float(previous["lat"]), float(previous["lon"]))
            for previous in consensus_suggestions), default=None)
        consensus_suggestions.append({
            **site, "rank": len(consensus_suggestions) + 1,
            "selection_step": len(consensus_suggestions) + 1,
            "robust_core": site["selected_count"] == len(layouts),
            "nearest_prior_consensus_km": (round(float(nearest_prior), 2)
                                            if nearest_prior is not None else None),
            "nearby_candidates_suppressed": suppressed})
        remaining = survivors

    # Evaluate each sequential prefix under every original weight/coverage
    # configuration. This audits the final consensus without inventing a new
    # fifth set of objective weights.
    lock_existing = str(strategy) in ("existing_add", "simulated_annealing")
    base_pts = ([(float(row["lat"]), float(row["lon"])) for row in existing]
                if lock_existing else [])
    base_names = ([str(row.get("name") or "Existing ERMS") for row in existing]
                  if lock_existing else [])
    prefix_pts = list(base_pts); prefix_names = list(base_names)
    previous_by_set = []
    for config in rows:
        previous_by_set.append(evaluate_erms_layout(
            prefix_pts, districts, centroids, RI, reached_scenarios,
            R_c=float(config["coverage_radius_km"]), d_min=d_min,
            alpha=float(config["alpha"]), beta=float(config["beta"]),
            gamma=float(config["gamma"]), station_names=prefix_names))
    for suggestion in consensus_suggestions:
        prefix_pts.append((float(suggestion["lat"]), float(suggestion["lon"])))
        prefix_names.append(str(suggestion["site"]))
        current_by_set = []
        for config in rows:
            current_by_set.append(evaluate_erms_layout(
                prefix_pts, districts, centroids, RI, reached_scenarios,
                R_c=float(config["coverage_radius_km"]), d_min=d_min,
                alpha=float(config["alpha"]), beta=float(config["beta"]),
                gamma=float(config["gamma"]), station_names=prefix_names))
        deltas = [current["J"] - previous["J"]
                  for current, previous in zip(current_by_set, previous_by_set)]
        suggestion["mean_cross_set_delta_J"] = float(np.mean(deltas)) if deltas else None
        suggestion["min_cross_set_delta_J"] = float(np.min(deltas)) if deltas else None
        suggestion["mean_cross_set_J_after"] = float(np.mean(
            [metric["J"] for metric in current_by_set])) if current_by_set else None
        previous_by_set = current_by_set
    final_consensus_performance = []
    for config, metrics in zip(rows, previous_by_set):
        final_consensus_performance.append({
            "no": config["no"], "name": config["name"],
            "alpha": config["alpha"], "beta": config["beta"],
            "gamma": config["gamma"],
            "coverage_radius_km": config["coverage_radius_km"], **metrics})
    final_J_values = [row["J"] for row in final_consensus_performance]
    final_consensus_summary = {
        "n_suggested": len(consensus_suggestions),
        "target_site_count": consensus_target_size,
        "minimum_spacing_km": consensus_exclusion_km,
        "mean_J": float(np.mean(final_J_values)) if final_J_values else None,
        "min_J": float(np.min(final_J_values)) if final_J_values else None,
        "max_J": float(np.max(final_J_values)) if final_J_values else None}

    fig, axes = plt.subplots(2, 1, figsize=(max(10.5, len(rows) * 1.6), 8.2),
                             dpi=125, gridspec_kw={"height_ratios": [1.05, 1.0]})
    x = np.arange(len(rows)); width = 0.20
    axes[0].bar(x - 1.5 * width, [row["J"] for row in rows], width,
                color="#7d1735", label="Objective J")
    axes[0].bar(x - .5 * width, [row["J1"] for row in rows], width,
                color="#176b87", label="J1 captured risk")
    axes[0].bar(x + .5 * width, [row["J2"] for row in rows], width,
                color="#2e8b57", label="J2 detection")
    axes[0].bar(x + 1.5 * width, [row["J3"] for row in rows], width,
                color="#d17a28", label="J3 raw redundancy")
    config_labels = [f"{row['name']}\nRc={row['coverage_radius_km']:g} km" for row in rows]
    axes[0].set_xticks(x, config_labels, rotation=20, ha="right")
    axes[0].set_ylabel("Objective/component value")
    axes[0].set_title("ERMS objective robustness across weight–coverage configurations",
                      fontweight="bold")
    axes[0].grid(axis="y", alpha=.22); axes[0].legend(fontsize=8, ncol=4)
    all_site_keys = [row["site_id"] for row in site_stability]
    if all_site_keys:
        membership = np.asarray([[1 if site_key in layout else 0 for layout in layouts]
                                 for site_key in all_site_keys], dtype=float)
        axes[1].imshow(membership, aspect="auto", vmin=0, vmax=1, cmap="YlGn")
        axes[1].set_xticks(range(len(rows)), config_labels,
                          rotation=20, ha="right")
        axes[1].set_yticks(range(len(all_site_keys)),
                          [row["site"] for row in site_stability])
        axes[1].set_title("Suggested-site stability (green = selected)",
                          fontweight="bold")
        for yi in range(len(all_site_keys)):
            for xi in range(len(rows)):
                axes[1].text(xi, yi, "✓" if membership[yi, xi] else "·",
                             ha="center", va="center", fontsize=9)
    else:
        axes[1].axis("off")
        axes[1].text(.5, .5, "No proposed site under the configured weight sets",
                     ha="center", va="center")
    fig.tight_layout()
    png = _png(fig)
    mean_jaccard = (float(np.mean([row["jaccard"] for row in pairwise]))
                    if pairwise else 1.0)
    robust_core = [row["site"] for row in site_stability
                   if row["selected_count"] == len(layouts)]
    return {"rows": rows, "pairwise": pairwise,
            "site_stability": site_stability,
            "mean_pairwise_jaccard": mean_jaccard,
            "robust_core_sites": robust_core,
            "consensus_suggestions": consensus_suggestions,
            "consensus_size": len(consensus_suggestions),
            "consensus_target_size": consensus_target_size,
            "consensus_coverage_radius_km": consensus_coverage_radius_km,
            "consensus_minimum_spacing_km": consensus_exclusion_km,
            "final_consensus_performance": final_consensus_performance,
            "final_consensus_summary": final_consensus_summary,
            "consensus_rule": ("Sequential spatial consensus: rank each candidate by the number "
                               "of weight–coverage configurations selecting that point or an "
                               f"alternative within {consensus_exclusion_km:g} km, followed by "
                               "exact selection frequency, selection order and marginal dJ. "
                               "Select one point at a time and suppress every remaining candidate "
                               f"within {consensus_exclusion_km:g} km before the next step. Continue "
                               f"until the median target of {consensus_target_size} new site(s), or "
                               "until no spatially separated candidate remains. A point missing "
                               "from only one configuration remains near-consensus."),
            "n_weight_sets": len(rows), "include_j3": bool(include_j3),
            "excluded_redundancy_pairs": [list(pair)
                                          for pair in ERMS_REDUNDANCY_EXCLUDED_PAIRS],
            "png": png}


def plot_erms_objective_trace(opt):
    """Objective J and components versus total detector count."""
    trace = (opt or {}).get("trace") or []
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=120)
    if not trace:
        ax.text(0.5, 0.5, "No ERMS optimization trace", ha="center", va="center")
        ax.axis("off")
    else:
        x = [row["n_detectors"] for row in trace]
        ax.plot(x, [row["J"] for row in trace], "-o", lw=2.8, ms=6,
                color="#7d1735", label="Objective J")
        ax.plot(x, [row["J1"] for row in trace], "--", lw=1.4,
                color="#176b87", label="J1 captured risk")
        ax.plot(x, [row["J2"] for row in trace], "--", lw=1.4,
                color="#2e8b57", label="J2 scenario detection")
        ax.plot(x, [row["J3"] for row in trace], ":", lw=1.5,
                color="#c0603a", label="J3 redundancy penalty")
        target = opt.get("j_target")
        if target is not None:
            ax.axhline(float(target), color="#222", ls="--", lw=1.1,
                       label=f"Target J = {float(target):.3f}")
        ax.scatter([x[0]], [trace[0]["J"]], s=75, marker="s", color="#176b87", zorder=5,
                   label=f"{trace[0].get('district', 'Design baseline')} ({x[0]} detectors)")
        ax.set_xlabel("Total number of detectors in evaluated layout")
        ax.set_ylabel("Objective/component value")
        weights = opt.get("weights", {})
        formula = (f"J = {weights.get('alpha', 0.5):.2f} J1 + "
                   f"{weights.get('beta', 0.4):.2f} J2")
        if weights.get("include_j3", True):
            formula += f" - {weights.get('gamma', 0.1):.2f} J3"
        ax.set_title(
            f"ERMS optimization — {opt.get('strategy_label', 'layout design')}\n{formula}")
        ax.grid(True, alpha=.22); ax.legend(fontsize=8, ncol=2)
        ax.set_xticks(x)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def analyse_existing_erms(stations, districts, centroids, risk, frequencies, doses,
                          populations, reached_scenarios, radius_km=100.0,
                          d_min_km=100.0, alpha=0.50, beta=0.40,
                          gamma=0.10, include_j3=True):
    """Evaluate coverage and leave-one-out importance of every existing ERMS."""
    if not stations or not districts:
        return [], None, None, None, None, {"n_stations": len(stations or []),
                                           "error": "No ERMS data"}
    selected_weight = normalize_erms_weight_sets(
        [{"alpha": alpha, "beta": beta, "gamma": gamma}],
        include_j3=include_j3)[0]
    alpha, beta, gamma = (selected_weight["alpha"], selected_weight["beta"],
                          selected_weight["gamma"])
    M = len(districts); N = len(stations)
    station_pts = [(float(row["lat"]), float(row["lon"])) for row in stations]
    station_names = [str(row.get("name") or f"ERMS {i + 1}")
                     for i, row in enumerate(stations)]
    dist = _haversine_distance_matrix(centroids, station_pts)
    cover = dist <= float(radius_km)
    risk_arr = np.zeros(M, dtype=float); freq_arr = np.zeros(M, dtype=float)
    dose_arr = np.zeros(M, dtype=float); pop_arr = np.zeros(M, dtype=float)
    for target, source in ((risk_arr, risk), (freq_arr, frequencies),
                           (dose_arr, doses), (pop_arr, populations)):
        raw = np.asarray(source if source is not None else [], dtype=float).ravel()
        target[:min(M, raw.size)] = raw[:M]
    eligible = risk_arr > 0
    total_risk = float(np.sum(risk_arr)) or 1.0
    scenario_matrix = np.zeros((len(reached_scenarios or []), M), dtype=bool)
    for si, reached in enumerate(reached_scenarios or []):
        valid = [int(di) for di in reached if 0 <= int(di) < M]
        if valid:
            scenario_matrix[si, valid] = True
    coverage_count = np.sum(cover, axis=1)
    baseline = evaluate_erms_layout(
        station_pts, districts, centroids, risk_arr, reached_scenarios,
        R_c=radius_km, d_min=d_min_km, alpha=alpha, beta=beta, gamma=gamma,
        station_names=station_names)
    station_pair = _haversine_distance_matrix(station_pts, station_pts)
    rows = []
    for j, station in enumerate(stations):
        covered = cover[:, j] & eligible
        unique = covered & (coverage_count == 1)
        covered_idx = np.flatnonzero(covered)
        unique_idx = np.flatnonzero(unique)
        if scenario_matrix.size and covered_idx.size:
            detected = np.any(scenario_matrix[:, covered_idx], axis=1)
        else:
            detected = np.zeros(len(reached_scenarios or []), dtype=bool)
        without_pts = station_pts[:j] + station_pts[j + 1:]
        without_names = station_names[:j] + station_names[j + 1:]
        without = evaluate_erms_layout(
            without_pts, districts, centroids, risk_arr, reached_scenarios,
            R_c=radius_km, d_min=d_min_km, alpha=alpha, beta=beta, gamma=gamma,
            station_names=without_names)
        other_distances = np.delete(station_pair[j], j)
        nearest_other = float(np.min(other_distances)) if other_distances.size else None
        other_indices = [index for index in range(N) if index != j]
        penalty_distances = np.asarray([
            distance for distance, other_index in zip(other_distances, other_indices)
            if not _erms_pair_is_excluded(station_names[j], station_names[other_index])
        ], dtype=float)
        pair_penalties = (
            np.maximum(0.0, (float(d_min_km) - penalty_distances) / float(d_min_km))
            if penalty_distances.size else np.asarray([]))
        positive_doses = dose_arr[covered & (dose_arr > 0)]
        rows.append({
            "station": str(station.get("name") or f"ERMS {j + 1}"),
            "lat": float(station["lat"]), "lon": float(station["lon"]),
            "coverage_radius_km": float(radius_km),
            "covered_risk_districts": int(covered_idx.size),
            "uniquely_covered_risk_districts": int(unique_idx.size),
            "captured_risk": float(np.sum(risk_arr[covered])),
            "captured_risk_fraction": float(np.sum(risk_arr[covered]) / total_risk),
            "unique_risk": float(np.sum(risk_arr[unique])),
            "unique_risk_fraction": float(np.sum(risk_arr[unique]) / total_risk),
            "scenario_detections": int(np.sum(detected)),
            "scenario_denominator": int(len(reached_scenarios or [])),
            "scenario_detection_rate": float(np.mean(detected)) if detected.size else 0.0,
            "station_total_J1": float(np.sum(risk_arr[covered]) / total_risk),
            "station_total_J2": float(np.mean(detected)) if detected.size else 0.0,
            "station_total_J1_J2": float(
                alpha * (np.sum(risk_arr[covered]) / total_risk) +
                beta * (np.mean(detected) if detected.size else 0.0)),
            "covered_population": int(round(float(np.sum(pop_arr[covered])))),
            "mean_passage_frequency": (float(np.mean(freq_arr[covered]))
                                       if covered_idx.size else 0.0),
            "std_passage_frequency": (float(np.std(freq_arr[covered]))
                                      if covered_idx.size else 0.0),
            "maximum_dose_msv": (float(np.max(positive_doses))
                                 if positive_doses.size else None),
            "mean_positive_dose_msv": (float(np.mean(positive_doses))
                                       if positive_doses.size else None),
            "std_positive_dose_msv": (float(np.std(positive_doses))
                                      if positive_doses.size else None),
            "nearest_existing_erms_km": nearest_other,
            "erms_within_100km": int(np.sum(other_distances < float(d_min_km))),
            "mean_redundancy_penalty": (float(np.mean(pair_penalties))
                                        if pair_penalties.size else 0.0),
            "std_redundancy_penalty": (float(np.std(pair_penalties))
                                       if pair_penalties.size else 0.0),
            "leave_one_out_delta_J": float(baseline["J"] - without["J"]),
            "leave_one_out_delta_J1": float(baseline["J1"] - without["J1"]),
            "leave_one_out_delta_J2": float(baseline["J2"] - without["J2"]),
            "leave_one_out_delta_J3": float(baseline["J3"] - without["J3"]),
            "leave_one_out_delta_J_no_redundancy": float(
                alpha * (baseline["J1"] - without["J1"]) +
                beta * (baseline["J2"] - without["J2"])),
            "weighted_delta_J1": float(alpha * (baseline["J1"] - without["J1"])),
            "weighted_delta_J2": float(beta * (baseline["J2"] - without["J2"])),
            "weighted_delta_J3": float(-gamma * (baseline["J3"] - without["J3"])),
        })
    rows.sort(key=lambda row: (-row["leave_one_out_delta_J"],
                               -row["unique_risk_fraction"], row["station"]))

    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.0), dpi=125)
    ax = axes[0, 0]; patches = []
    for district in districts:
        for ring in district.get("rings", []):
            if len(ring) >= 3:
                patches.append(MplPolygon(ring, closed=True))
    if patches:
        ax.add_collection(PatchCollection(
            patches, facecolor="#eef2f3", edgecolor="#aebcc4", linewidths=0.25))
    risk_pct = np.asarray([row["captured_risk_fraction"] * 100.0 for row in rows])
    sizes = 55.0 + 230.0 * np.asarray([row["scenario_detection_rate"] for row in rows])
    sc = ax.scatter([row["lon"] for row in rows], [row["lat"] for row in rows],
                    c=risk_pct, s=sizes, cmap="YlOrRd", edgecolors="#28363d",
                    linewidths=0.7, zorder=5)
    for row in rows:
        ax.annotate(row["station"], (row["lon"], row["lat"]), xytext=(3, 3),
                    textcoords="offset points", fontsize=7, zorder=6)
    cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.015)
    cb.set_label("Captured risk (%)")
    gx0 = min(d["bbox"][0] for d in districts); gx1 = max(d["bbox"][2] for d in districts)
    gy0 = min(d["bbox"][1] for d in districts); gy1 = max(d["bbox"][3] for d in districts)
    ax.set_xlim(gx0 - .35, gx1 + .35); ax.set_ylim(gy0 - .35, gy1 + .35)
    ax.set_aspect("equal", adjustable="box"); ax.set_title(
        "Existing ERMS spatial performance\ncolour = captured risk; size = scenario detection rate",
        fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(True, alpha=.16)

    names = [row["station"] for row in rows]; y = np.arange(N)
    axes[0, 1].barh(y, [row["captured_risk_fraction"] * 100 for row in rows],
                    color="#b33b52", alpha=.82, label="All captured risk")
    axes[0, 1].barh(y, [row["unique_risk_fraction"] * 100 for row in rows],
                    color="#e0a94e", alpha=.95, label="Uniquely captured risk")
    axes[0, 1].set_yticks(y, names); axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Share of total risk (%)"); axes[0, 1].set_title(
        "Risk coverage by station", fontweight="bold"); axes[0, 1].legend(fontsize=8)

    axes[1, 0].barh(y, [row["scenario_detection_rate"] * 100 for row in rows],
                    color="#176b87", alpha=.85)
    axes[1, 0].set_yticks(y, names); axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlim(0, 100); axes[1, 0].set_xlabel("Scenario detection rate (%)")
    axes[1, 0].set_title("Individual station detection opportunity", fontweight="bold")

    contributions = [row["leave_one_out_delta_J"] for row in rows]
    axes[1, 1].barh(y, contributions,
                    color=["#2e8b57" if value >= 0 else "#b33b52" for value in contributions],
                    alpha=.85)
    axes[1, 1].axvline(0, color="#333", lw=.8)
    axes[1, 1].set_yticks(y, names); axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Baseline J − J after removing station")
    axes[1, 1].set_title("Leave-one-out net objective contribution", fontweight="bold")
    for panel in axes.ravel()[1:]:
        panel.grid(axis="x", alpha=.2); panel.set_axisbelow(True)
    fig.suptitle("Performance analysis of each existing radiation-monitoring station",
                 fontsize=15, fontweight="bold", color="#0f3b54")
    fig.tight_layout(rect=(0, 0, 1, .96))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Standalone station performance (not leave-one-out).  Each ERMS is treated
    # as the only detector: J1 is its total captured-risk share and J2 is its
    # total scenario-detection rate. A single station has no pair redundancy J3.
    station_total_rows = sorted(rows, key=lambda row: (
        -row["station_total_J1_J2"], row["station"]))
    names_station_total = [row["station"] for row in station_total_rows]
    station_j1 = np.asarray([alpha * row["station_total_J1"]
                             for row in station_total_rows], dtype=float)
    station_j2 = np.asarray([beta * row["station_total_J2"]
                             for row in station_total_rows], dtype=float)
    station_combined = station_j1 + station_j2
    y_station_total = np.arange(len(station_total_rows))
    fig_station, ax_station = plt.subplots(
        figsize=(12.5, max(5.8, min(18.0, 0.30 * len(station_total_rows) + 2.2))),
        dpi=125)
    ax_station.barh(y_station_total, station_j1, color="#a93b52", alpha=.88,
                    label=f"{alpha:.2f} × total station J1 (captured risk)")
    ax_station.barh(y_station_total, station_j2, left=station_j1,
                    color="#176b87", alpha=.88,
                    label=f"{beta:.2f} × total station J2 (scenario detection)")
    ax_station.scatter(station_combined, y_station_total, marker="D", s=28,
                       color="#202a30", zorder=4,
                       label=f"Combined total {alpha:.2f} J1 + {beta:.2f} J2")
    ax_station.set_yticks(y_station_total, names_station_total)
    ax_station.invert_yaxis()
    ax_station.set_xlim(left=0.0)
    ax_station.set_xlabel("Standalone weighted station performance")
    ax_station.set_title("ERMS station vs total combination of J1 and J2\n"
                         "J1/J2 are evaluated for each station alone — not leave-one-out",
                         fontweight="bold", color="#0f3b54")
    ax_station.grid(axis="x", alpha=.22); ax_station.set_axisbelow(True)
    ax_station.legend(fontsize=8, loc="lower right")
    for position, value in enumerate(station_combined):
        ax_station.text(value, position, f" {value:.4f}", va="center",
                        ha="left", fontsize=7.5, color="#263238")
    fig_station.tight_layout()
    buf_station = io.BytesIO()
    fig_station.savefig(buf_station, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig_station)

    # Separate diagnostic requested for operational value without J3.  This
    # keeps the original full-objective figure unchanged and makes clear how
    # much risk capture and scenario detection are lost when each ERMS is removed.
    no_red_rows = sorted(rows, key=lambda row: (
        -row["leave_one_out_delta_J_no_redundancy"], row["station"]))
    names_no_red = [row["station"] for row in no_red_rows]
    risk_parts = np.asarray([alpha * row["leave_one_out_delta_J1"]
                             for row in no_red_rows], dtype=float)
    detection_parts = np.asarray([beta * row["leave_one_out_delta_J2"]
                                  for row in no_red_rows], dtype=float)
    total_no_red = risk_parts + detection_parts
    y_no_red = np.arange(len(no_red_rows))
    fig_nr, ax_nr = plt.subplots(
        figsize=(12.5, max(5.8, min(18.0, 0.30 * len(no_red_rows) + 2.2))), dpi=125)
    ax_nr.barh(y_no_red, risk_parts, color="#a93b52", alpha=.88,
               label=f"{alpha:.2f} × loss of captured risk (ΔJ1)")
    ax_nr.barh(y_no_red, detection_parts, left=risk_parts, color="#176b87", alpha=.88,
               label=f"{beta:.2f} × loss of scenario detection (ΔJ2)")
    ax_nr.axvline(0, color="#333", lw=.8)
    ax_nr.set_yticks(y_no_red, names_no_red); ax_nr.invert_yaxis()
    ax_nr.set_xlabel("Leave-one-out contribution without redundancy factor")
    ax_nr.set_title("Existing ERMS leave-one-out contribution from J1 and J2\n"
                    f"ΔJ(no redundancy) = {alpha:.2f} ΔJ1 + {beta:.2f} ΔJ2",
                    fontweight="bold", color="#0f3b54")
    ax_nr.grid(axis="x", alpha=.22); ax_nr.set_axisbelow(True)
    ax_nr.legend(fontsize=8, loc="lower right")
    for position, value in enumerate(total_no_red):
        ax_nr.text(value, position, f" {value:.4f}", va="center", ha="left",
                   fontsize=7.5, color="#263238")
    fig_nr.tight_layout()
    buf_nr = io.BytesIO()
    fig_nr.savefig(buf_nr, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig_nr)

    # Full weighted combination: show beneficial J1/J2 components and the J3
    # redundancy term with its true negative sign in the common objective.
    full_rows = sorted(rows, key=lambda row: (
        -row["leave_one_out_delta_J"], row["station"]))
    names_full = [row["station"] for row in full_rows]
    part_j1 = np.asarray([row["weighted_delta_J1"] for row in full_rows], dtype=float)
    part_j2 = np.asarray([row["weighted_delta_J2"] for row in full_rows], dtype=float)
    part_j3 = np.asarray([row["weighted_delta_J3"] for row in full_rows], dtype=float)
    total_full = part_j1 + part_j2 + part_j3
    y_full = np.arange(len(full_rows))
    fig_full, ax_full = plt.subplots(
        figsize=(12.5, max(5.8, min(18.0, 0.30 * len(full_rows) + 2.2))), dpi=125)
    ax_full.barh(y_full, part_j1, color="#a93b52", alpha=.88,
                 label=f"+{alpha:.2f} × ΔJ1 captured risk")
    ax_full.barh(y_full, part_j2, left=part_j1, color="#176b87", alpha=.88,
                 label=f"+{beta:.2f} × ΔJ2 scenario detection")
    j3_left = np.where(part_j3 >= 0.0, part_j1 + part_j2, 0.0)
    ax_full.barh(y_full, part_j3, left=j3_left, color="#d17a28", alpha=.90,
                 label=f"−{gamma:.2f} × ΔJ3 redundancy")
    ax_full.scatter(total_full, y_full, marker="D", s=28, color="#202a30",
                    zorder=4, label="Net leave-one-out ΔJ")
    ax_full.axvline(0, color="#333", lw=.9)
    ax_full.set_yticks(y_full, names_full); ax_full.invert_yaxis()
    ax_full.set_xlabel("Weighted leave-one-out objective contribution")
    full_formula = f"ΔJ = {alpha:.2f} ΔJ1 + {beta:.2f} ΔJ2"
    if include_j3:
        full_formula += f" − {gamma:.2f} ΔJ3"
    else:
        full_formula += " (J3 excluded)"
    ax_full.set_title("ERMS station vs weighted objective components\n" + full_formula,
                      fontweight="bold", color="#0f3b54")
    ax_full.grid(axis="x", alpha=.22); ax_full.set_axisbelow(True)
    ax_full.legend(fontsize=8, loc="lower right")
    for position, value in enumerate(total_full):
        ax_full.annotate(f"{value:.4f}", (value, position),
                         xytext=(5 if value >= 0 else -5, 0),
                         textcoords="offset points", va="center",
                         ha="left" if value >= 0 else "right", fontsize=7.5)
    fig_full.tight_layout()
    buf_full = io.BytesIO()
    fig_full.savefig(buf_full, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig_full)
    summary = {
        "n_stations": N, "coverage_radius_km": float(radius_km),
        "scenario_denominator": len(reached_scenarios or []),
        "baseline_J": baseline["J"], "baseline_J1": baseline["J1"],
        "baseline_J2": baseline["J2"], "baseline_J3": baseline["J3"],
        "baseline_J_no_redundancy": alpha * baseline["J1"] + beta * baseline["J2"],
        "weights": {"alpha": alpha, "beta": beta, "gamma": gamma,
                    "include_j3": bool(include_j3)},
        "excluded_redundancy_pairs": [list(pair)
                                      for pair in ERMS_REDUNDANCY_EXCLUDED_PAIRS],
        "risk_districts": int(np.sum(eligible)),
        "risk_districts_covered": int(np.sum(np.any(cover, axis=1) & eligible)),
        "highest_net_contributor": rows[0]["station"] if rows else None,
        "highest_no_redundancy_contributor": (no_red_rows[0]["station"]
                                                if no_red_rows else None),
        "highest_standalone_J1_J2_station": (station_total_rows[0]["station"]
                                              if station_total_rows else None),
        "highest_standalone_J1_J2": (station_total_rows[0]["station_total_J1_J2"]
                                      if station_total_rows else None),
        "stations_with_unique_risk_coverage": int(sum(
            row["unique_risk_fraction"] > 0 for row in rows)),
    }
    return (rows, buf.getvalue(), buf_station.getvalue(), buf_nr.getvalue(),
            buf_full.getvalue(), summary)


def plot_npp_contribution(rows):
    """Five panels with real units so unlike metrics are not mixed on one axis."""
    if not rows:
        return None
    ordered = sorted(rows, key=lambda row: (-float(row.get("reach_frequency", 0.0)),
                                            -int(row.get("events_reached", 0)),
                                            str(row.get("npp", ""))))
    names = [str(row["npp"]) for row in ordered]
    palette = plt.cm.Set2(np.linspace(0.05, 0.95, max(len(names), 2)))[:len(names)]
    metrics = [
        ("reach_frequency", "Reach frequency", "%", lambda value: value * 100.0, ".1f"),
        ("events_reached", "Events reaching receptor", "events", float, ".0f"),
        ("population_affected", "Unique affected population", "people", float, ".0f"),
        ("maximum_dose_msv", "Maximum cumulative dose", "mSv", float, ".3g"),
        ("mean_dose_msv", "Mean cumulative dose", "mSv", float, ".3g"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.2), dpi=125)
    axes = axes.ravel(); x = np.arange(len(names))
    for ax, (key, title, unit, transform, value_fmt) in zip(axes, metrics):
        values = [transform(float(row.get(key) or 0.0)) for row in ordered]
        errors = ([float(row.get("std_dose_msv") or 0.0) for row in ordered]
                  if key == "mean_dose_msv" else None)
        bars = ax.bar(x, values, color=palette, edgecolor="white", linewidth=0.7,
                      width=0.68, yerr=errors, capsize=(4 if errors is not None else 0),
                      error_kw={"elinewidth": 1.0, "ecolor": "#28363d"})
        ax.set_xticks(x, names, rotation=35, ha="right"); ax.set_title(title, fontweight="bold")
        ax.set_ylabel(unit); ax.grid(axis="y", alpha=0.22); ax.set_axisbelow(True)
        if key == "population_affected":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(6, 6))
        labels = [(f"{value:.1f}%" if key == "reach_frequency" else
                   f"{int(round(value)):,}" if key in ("events_reached", "population_affected") else
                   format(value, value_fmt)) for value in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8, rotation=90)
        high = max((value + (errors[i] if errors is not None else 0.0)
                    for i, value in enumerate(values)), default=0.0)
        ax.set_ylim(0, high * 1.22 if high > 0 else 1.0)
    axes[-1].axis("off")
    axes[-1].text(0.02, 0.95,
        "Interpretation\n\nFrequency = reaching events / all scheduled start slots.\n"
        "Failed, missing and Focus-Traj-rejected slots remain in the denominator.\n"
        "Population counts each threshold-affected district once per NPP.\n"
        "Dose statistics use positive affected-district cumulative DG doses\n"
        "available across that NPP's scenarios.", va="top", fontsize=10,
        bbox={"boxstyle": "round,pad=.6", "facecolor": "#f2f6f7", "edgecolor": "#bfd0d5"})
    fig.suptitle("Contribution of each NPP to receptor-country impact", fontsize=15,
                 fontweight="bold", color="#0f3b54")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_npp_reach_timelines(raw_by_npp, receptor_country):
    """One reach timeline per NPP; same-date met scenarios become a reach fraction."""
    if not raw_by_npp:
        return None
    names = sorted(raw_by_npp, key=lambda npp: str(npp).lower())
    fig, axes = plt.subplots(len(names), 1,
                             figsize=(13.5, max(3.1, 2.65 * len(names))),
                             dpi=125, sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, npp_name in zip(axes, names):
        by_date = {}
        for stamp, reached, met in raw_by_npp[npp_name].get("timeline", []):
            by_date.setdefault(stamp, []).append(bool(reached))
        stamps = sorted(by_date)
        dates = [datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M") for stamp in stamps]
        fractions = [sum(by_date[stamp]) / len(by_date[stamp]) for stamp in stamps]
        ax.plot(dates, fractions, "-o", lw=1.7, ms=4.2, color="#15667f")
        ax.fill_between(dates, 0, fractions, step="mid", color="#2e9e5b", alpha=0.17)
        ax.axhline(0.5, color="#c58b32", lw=0.9, ls="--", alpha=0.75)
        runs = sum(len(values) for values in by_date.values())
        events = sum(sum(values) for values in by_date.values())
        ax.set_title(f"{npp_name} — {events}/{runs} scenarios reach "
                     f"({(events / runs * 100.0 if runs else 0.0):.1f}%)",
                     loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Reach\nfraction")
        ax.set_ylim(-0.05, 1.08); ax.set_yticks([0, 0.5, 1.0])
        ax.grid(True, alpha=0.2); ax.set_axisbelow(True)
        if len({entry[2] for entry in raw_by_npp[npp_name].get("timeline", [])}) > 1:
            ax.text(0.995, 0.04, "Same-date value = fraction of selected met datasets reaching",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                    color="#596a72")
    axes[-1].set_xlabel("Accident starting date (UTC)")
    fig.suptitle(f"Plume reach timeline by NPP — receptor: {receptor_country}",
                 fontsize=14, fontweight="bold", color="#0f3b54")
    fig.autofmt_xdate(rotation=28, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def build_accident_start_date_dose_analysis(saved, dose_scenarios, district_peak_records,
                                            reach_events=None):
    """Summarise dose outcomes against the imported accident starting dates.

    All successfully imported dispersion files are retained on the time axis,
    including dates without a matching cumulative-dose TXT.  When several NPP
    or meteorological folders share a start time, their dose statistics are
    pooled without treating the cumulative-dose record/end time as the launch.
    """
    grouped = {}

    def row_for(stamp):
        return grouped.setdefault(str(stamp), {
            "start_utc": str(stamp), "imported_dispersion_scenarios": 0,
            "events_reached": 0, "reach_evaluated_scenarios": 0,
            "dose_scenarios": 0, "npps": set(), "met_datasets": set(),
            "global_doses": [], "receptor_doses": [],
            "peak_district_doses": [], "peak_districts": []})

    for stamp, path, _fname, _status in saved or []:
        if path and os.path.isfile(path):
            row_for(stamp)["imported_dispersion_scenarios"] += 1
    for event in reach_events or []:
        stamp = event.get("start_utc")
        if not stamp:
            continue
        row = row_for(stamp)
        row["reach_evaluated_scenarios"] += 1
        row["events_reached"] += int(bool(event.get("reached")))
        if event.get("npp"):
            row["npps"].add(str(event["npp"]))
        if event.get("met"):
            row["met_datasets"].add(str(event["met"]))
    for scenario in dose_scenarios or []:
        stamp = scenario.get("start_utc")
        if not stamp:
            continue
        row = row_for(stamp); row["dose_scenarios"] += 1
        if scenario.get("npp"):
            row["npps"].add(str(scenario["npp"]))
        if scenario.get("met"):
            row["met_datasets"].add(str(scenario["met"]))
        for key, target in (("global_max_msv", "global_doses"),
                            ("receptor_max_msv", "receptor_doses")):
            value = scenario.get(key)
            if isinstance(value, (int, float)) and np.isfinite(value):
                row[target].append(max(float(value), 0.0))
    for di, record in (district_peak_records or {}).items():
        stamp = record.get("start_utc")
        value = record.get("value")
        if not stamp or not isinstance(value, (int, float)):
            continue
        row = row_for(stamp)
        row["peak_district_doses"].append(max(float(value), 0.0))
        row["peak_districts"].append(int(di))
        if record.get("npp"):
            row["npps"].add(str(record["npp"]))

    rows = []
    for stamp in sorted(grouped):
        raw = grouped[stamp]
        gd = raw["global_doses"]; rd = raw["receptor_doses"]
        pd = raw["peak_district_doses"]
        rows.append({
            "start_utc": stamp, "start_accident_date": stamp[:10],
            "imported_dispersion_scenarios": raw["imported_dispersion_scenarios"],
            "events_reached": raw["events_reached"],
            "reach_evaluated_scenarios": raw["reach_evaluated_scenarios"],
            "dose_scenarios": raw["dose_scenarios"],
            "npps": sorted(raw["npps"]), "met_datasets": sorted(raw["met_datasets"]),
            "maximum_global_dose_msv": max(gd) if gd else None,
            "mean_global_dose_msv": float(np.mean(gd)) if gd else None,
            "std_global_dose_msv": float(np.std(gd)) if gd else None,
            "maximum_receptor_dose_msv": max(rd) if rd else None,
            "mean_receptor_dose_msv": float(np.mean(rd)) if rd else None,
            "std_receptor_dose_msv": float(np.std(rd)) if rd else None,
            "districts_with_overall_maximum": len(raw["peak_districts"]),
            "maximum_attributed_district_dose_msv": max(pd) if pd else None,
            "mean_attributed_district_dose_msv": float(np.mean(pd)) if pd else None,
            "std_attributed_district_dose_msv": float(np.std(pd)) if pd else None,
        })
    if not rows:
        return [], None, {"n_start_dates": 0, "n_dates_with_dose": 0}

    dates = [datetime.datetime.strptime(row["start_utc"], "%Y-%m-%d %H:%M")
             for row in rows]
    global_max = [row["maximum_global_dose_msv"] for row in rows]
    global_mean = [row["mean_global_dose_msv"] for row in rows]
    global_std = [row["std_global_dose_msv"] for row in rows]
    receptor_max = [row["maximum_receptor_dose_msv"] for row in rows]
    receptor_mean = [row["mean_receptor_dose_msv"] for row in rows]
    receptor_std = [row["std_receptor_dose_msv"] for row in rows]
    district_counts = [row["districts_with_overall_maximum"] for row in rows]
    reached_event_counts = [row["events_reached"] for row in rows]
    fig, axes = plt.subplots(4, 1, figsize=(13.5, 12.0), dpi=125, sharex=True)
    if len(dates) > 1:
        numeric_dates = np.asarray([date.timestamp() / 86400.0 for date in dates], float)
        positive_gaps = np.diff(np.sort(np.unique(numeric_dates)))
        positive_gaps = positive_gaps[positive_gaps > 0]
        bar_width = max(0.06, min(0.72 * float(np.median(positive_gaps)), 0.80)) \
            if positive_gaps.size else 0.65
    else:
        bar_width = 0.65

    def finite_series(values):
        return np.asarray([np.nan if value is None else float(value)
                           for value in values], dtype=float)

    axes[0].plot(dates, finite_series(global_max), "-o", color="#8f243b", lw=1.7,
                 ms=4, label="Maximum across imported dose scenarios")
    global_mean_arr = finite_series(global_mean); global_std_arr = finite_series(global_std)
    axes[0].plot(dates, global_mean_arr, "-o", color="#176b87", lw=1.4,
                 ms=3.5, label="Mean across imported dose scenarios")
    axes[0].fill_between(dates, np.maximum(global_mean_arr - global_std_arr, 0.0),
                         global_mean_arr + global_std_arr, color="#176b87", alpha=.16,
                         label="Mean ± SD")
    axes[0].set_ylabel("Domain dose\n(mSv)"); axes[0].legend(fontsize=8)
    axes[0].set_title("Cumulative effective dose by accident starting date",
                      loc="left", fontweight="bold")
    axes[1].plot(dates, finite_series(receptor_max), "-o", color="#2e8b57", lw=1.7,
                 ms=4, label="Maximum reaching receptor country")
    receptor_mean_arr = finite_series(receptor_mean); receptor_std_arr = finite_series(receptor_std)
    axes[1].plot(dates, receptor_mean_arr, "-o", color="#176b87", lw=1.3,
                 ms=3.2, label="Mean reaching receptor country")
    axes[1].fill_between(dates, np.maximum(receptor_mean_arr - receptor_std_arr, 0.0),
                         receptor_mean_arr + receptor_std_arr, color="#176b87", alpha=.16,
                         label="Mean ± SD")
    axes[1].set_ylabel("Receptor dose\n(mSv)"); axes[1].legend(fontsize=8)
    axes[2].bar(dates, district_counts, width=bar_width, color="#c58b32", alpha=0.85,
                label="Affected districts whose overall maximum is attributed to this start")
    axes[2].set_ylabel("District count")
    axes[2].set_title("District count vs Accident starting date",
                      loc="left", fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[3].bar(dates, reached_event_counts, width=bar_width,
                color="#6f4b8b", alpha=0.86,
                label="Threshold-qualified events reaching receptor country")
    axes[3].plot(dates, reached_event_counts, color="#43295b", marker="o", lw=1.2,
                 ms=3.5, alpha=0.9)
    axes[3].set_ylabel("Events reached")
    axes[3].set_xlabel("Accident starting date (UTC)")
    axes[3].set_title("Total of events reached vs Accident starting date",
                      loc="left", fontweight="bold")
    axes[3].legend(fontsize=8)
    for ax in axes:
        ax.grid(True, alpha=0.2); ax.set_axisbelow(True)
    fig.suptitle("Dose outcome and affected-district maximum attribution by imported start date",
                 fontsize=14, fontweight="bold", color="#0f3b54")
    fig.autofmt_xdate(rotation=28, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    dated = [row for row in rows if row["dose_scenarios"] > 0]
    highest = max(dated, key=lambda row: row["maximum_global_dose_msv"] or 0.0) if dated else None
    most_districts = max(rows, key=lambda row: row["districts_with_overall_maximum"])
    most_reached_events = max(rows, key=lambda row: row["events_reached"])
    summary = {
        "n_start_dates": len(rows), "n_dates_with_dose": len(dated),
        "total_imported_events": int(sum(row["imported_dispersion_scenarios"]
                                         for row in rows)),
        "total_events_reached": int(sum(reached_event_counts)),
        "most_reached_events_start_utc": (most_reached_events["start_utc"]
                                           if most_reached_events["events_reached"] else None),
        "most_reached_events_count": int(most_reached_events["events_reached"]),
        "highest_global_dose_start_utc": highest["start_utc"] if highest else None,
        "highest_global_dose_msv": highest["maximum_global_dose_msv"] if highest else None,
        "most_district_maxima_start_utc": (most_districts["start_utc"]
                                            if most_districts["districts_with_overall_maximum"] else None),
        "most_district_maxima_count": most_districts["districts_with_overall_maximum"],
    }
    return rows, buf.getvalue(), summary


# ---- optional along-path / along-plume weather relationship analysis ----
WEATHER_REL_FIELDS = [
    ("wind_speed", "Wind speed", "m/s"),
    ("wind_direction", "Transport direction", "deg"),
    ("temp_c", "2-m temperature", "deg C"),
    ("blh_m", "Boundary-layer height", "m"),
    ("ustar_ms", "Friction velocity u*", "m/s"),
    ("precip_mm", "Precipitation", "mm/step"),
    ("sp_hpa", "Surface pressure", "hPa"),
    ("msl_hpa", "Mean sea-level pressure", "hPa"),
    ("ventilation_index", "Ventilation index", "m2/s"),
]


def _nearest_era5_slot(value):
    """Round a parcel/plume time to the nearest 3-hour ERA5 analysis slot."""
    value = value.replace(minute=0, second=0, microsecond=0)
    return value + datetime.timedelta(hours=(int(round(value.hour / 3.0)) * 3 - value.hour))


def sample_weather_moving_points(samples):
    """Sample ERA5 surface weather at moving trajectory/plume locations.

    ``samples`` contains scenario, datetime, latitude and longitude. Reads each
    monthly GRIB once and returns one compact weather record per requested point.
    This is intentionally opt-in because a long trajectory ensemble can require
    thousands of nearest-grid lookups.
    """
    import time as _time
    started = _time.perf_counter()
    prepared = []
    groups = {}
    for item in samples or []:
        when = item.get("datetime")
        if not isinstance(when, datetime.datetime):
            continue
        rec = dict(item); rec["weather_time"] = _nearest_era5_slot(when)
        # ERA5 surface fields are on a 0.25-degree grid. Snap requests to that
        # grid so trajectories sharing a time/cell reuse one nearest lookup.
        rec["_weather_cell"] = (round(float(rec["lat"]) * 4.0) / 4.0,
                                round(float(rec["lon"]) * 4.0) / 4.0)
        idx = len(prepared); prepared.append(rec)
        slot = rec["weather_time"]
        groups.setdefault((MONTHS[slot.month - 1], slot.year), {}).setdefault(
            (int(slot.strftime("%Y%m%d")), slot.hour * 100), {}).setdefault(
                rec["_weather_cell"], []).append(idx)
    raw = {i: {} for i in range(len(prepared))}
    keep = {"10u", "10v", "2t", "sp", "msl", "blh", "zust", "tp"}
    missing_months = []
    nearest_index_resolutions = 0
    for (month, year), wanted in groups.items():
        path = find_2d(month, year)
        if not path:
            missing_months.append(f"{month}{year}"); continue
        max_date = max(key[0] for key in wanted)
        cell_indices = {}
        with _LOCK:
            with open(path, "rb") as fh:
                while True:
                    gid = ec.codes_grib_new_from_file(fh)
                    if gid is None:
                        break
                    d = int(ec.codes_get(gid, "validityDate"))
                    if d > max_date:
                        ec.codes_release(gid); break
                    tm = int(ec.codes_get(gid, "validityTime"))
                    cells = wanted.get((d, tm))
                    if cells:
                        sn = ec.codes_get(gid, "shortName")
                        if sn in keep:
                            for cell_lat, cell_lon in cells:
                                if (cell_lat, cell_lon) in cell_indices:
                                    continue
                                try:
                                    cell_indices[(cell_lat, cell_lon)] = int(
                                        ec.codes_grib_find_nearest(
                                            gid, cell_lat, cell_lon)[0]["index"])
                                    nearest_index_resolutions += 1
                                except Exception:
                                    pass
                            try:
                                values = ec.codes_get_values(gid)
                            except Exception:
                                values = None
                            for cell, indices in cells.items():
                                grid_index = cell_indices.get(cell)
                                if values is None or grid_index is None:
                                    continue
                                try:
                                    val = values[grid_index]
                                    for idx in indices:
                                        raw[idx][sn] = float(val)
                                except Exception:
                                    pass
                    ec.codes_release(gid)
    output = []
    for idx, item in enumerate(prepared):
        src = raw[idx]
        u = src.get("10u"); v = src.get("10v")
        out = {k: v for k, v in item.items()
               if k not in ("datetime", "_weather_cell")}
        out["datetime"] = item["datetime"].strftime("%Y-%m-%d %H:%M")
        out["weather_time"] = item["weather_time"].strftime("%Y-%m-%d %H:%M")
        if u is not None and v is not None:
            out["wind_speed"] = math.hypot(u, v)
            from_dir = (270.0 - math.degrees(math.atan2(v, u))) % 360.0
            out["wind_direction"] = (from_dir + 180.0) % 360.0
        out["temp_c"] = src.get("2t") - 273.15 if src.get("2t") is not None else None
        out["blh_m"] = src.get("blh")
        out["ustar_ms"] = src.get("zust")
        out["precip_mm"] = max(src.get("tp", 0.0), 0.0) * 1000.0 if "tp" in src else None
        out["sp_hpa"] = src.get("sp") / 100.0 if src.get("sp") is not None else None
        out["msl_hpa"] = src.get("msl") / 100.0 if src.get("msl") is not None else None
        if out.get("wind_speed") is not None and out.get("blh_m") is not None:
            out["ventilation_index"] = out["wind_speed"] * out["blh_m"]
        output.append(out)
    unique_cells = sum(len(cells) for monthly in groups.values()
                       for cells in monthly.values())
    return output, missing_months, {
        "requested_points": len(prepared), "unique_time_grid_cells": unique_cells,
        "lookup_reuse_factor": round(len(prepared) / max(unique_cells, 1), 2),
        "nearest_index_resolutions": nearest_index_resolutions,
        "seconds": round(_time.perf_counter() - started, 3),
        "spatial_grid_deg": 0.25}


def _circular_weather_stats(values):
    values = np.asarray(values, float) % 360.0
    rad = np.radians(values)
    c = float(np.mean(np.cos(rad))); s = float(np.mean(np.sin(rad)))
    mean = math.degrees(math.atan2(s, c)) % 360.0
    resultant = max(math.hypot(c, s), 1e-9)
    std = math.degrees(math.sqrt(max(-2.0 * math.log(resultant), 0.0)))
    # Observed direction with the smallest total angular distance.
    median = float(values[int(np.argmin([
        np.sum(np.abs((values - candidate + 180.0) % 360.0 - 180.0))
        for candidate in values]))])
    return mean, std, median


def _clean_relation_weather(values, key):
    vals = np.asarray(values, float)
    if key == "wind_direction":
        return vals[np.isfinite(vals) & (vals >= 0.0) & (vals <= 360.0)], 0
    var_name = {"wind_speed": "wspd", "temp_c": "t2m", "blh_m": "blh",
                "ustar_ms": "zust", "precip_mm": "tp", "sp_hpa": "sp",
                "msl_hpa": "msl"}.get(key, key)
    cleaned, rejected = filter_weather_outliers(vals, var_name)
    return cleaned[np.isfinite(cleaned)], int(np.sum(rejected))


def _weather_relation_plot(records, kind, country):
    valid = [r for r in records if r.get("start_dt")]
    if not valid:
        return None
    valid.sort(key=lambda r: r["start_dt"])
    fig, axes = plt.subplots(5, 2, figsize=(14, 16), sharex=True)
    for ax, (key, label, unit) in zip(axes.flat, WEATHER_REL_FIELDS):
        x = [r["start_dt"] for r in valid]
        mean = np.asarray([r.get(f"wx_{key}_mean", np.nan) for r in valid], float)
        std = np.asarray([r.get(f"wx_{key}_std", np.nan) for r in valid], float)
        med = np.asarray([r.get(f"wx_{key}_median", np.nan) for r in valid], float)
        ax.plot(x, mean, color="#176b87", marker="o", ms=3, lw=1.4, label="mean")
        if key != "wind_direction":
            ax.fill_between(x, mean - std, mean + std, color="#79b7c9", alpha=.25,
                            label="mean +/- within-path SD")
        ax.plot(x, med, color="#b23b3b", ls="--", lw=1.2, label="median")
        if key != "wind_direction":
            ax.fill_between(x, med - std, med + std, color="#b23b3b", alpha=.07,
                            label="median +/- within-path SD")
        if key == "wind_direction":
            ax.set_ylim(0, 360); ax.set_yticks([0, 90, 180, 270, 360])
        ax.set_title(label); ax.set_ylabel(unit); ax.grid(alpha=.2)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=7, ncol=2)
    for ax in axes[-1, :]:
        ax.tick_params(axis="x", rotation=30)
    subject = "trajectory pathway" if kind == "trajectory" else "dispersion"
    fig.suptitle(f"Weather throughout each {subject} vs starting date — {country}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .975])
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=145, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def build_weather_relation(samples, outcomes_by_scenario, kind, country,
                           launch_stability=None):
    """Aggregate moving-point weather and relate it to one outcome row per run."""
    sampled, missing_months, sampling_efficiency = sample_weather_moving_points(samples)
    grouped = {}
    for rec in sampled:
        grouped.setdefault(rec.get("scenario"), []).append(rec)
    records = []
    for scenario, outcome in outcomes_by_scenario.items():
        seq = grouped.get(scenario, [])
        row = dict(outcome); row["scenario"] = scenario
        scenario_parts = str(scenario).split("|")
        if len(scenario_parts) >= 3:
            row["npp"] = scenario_parts[0]
            row["analysis_unit"] = f"{scenario_parts[0]}|{scenario_parts[-1]}"
        try:
            row["start_dt"] = datetime.datetime.strptime(
                str(row.get("start_utc") or scenario), "%Y-%m-%d %H:%M")
        except Exception:
            row["start_dt"] = None
        row["weather_points"] = len(seq)
        for key, _label, _unit in WEATHER_REL_FIELDS:
            vals, _rejected = _clean_relation_weather(
                [x.get(key) for x in seq if isinstance(x.get(key), (int, float))], key)
            if not vals.size:
                continue
            if key == "wind_direction":
                mean, std, median = _circular_weather_stats(vals)
            else:
                mean, std, median = float(np.mean(vals)), float(np.std(vals)), float(np.median(vals))
            row[f"wx_{key}_mean"] = mean
            row[f"wx_{key}_std"] = std
            row[f"wx_{key}_median"] = median
            if key == "precip_mm":
                row["wx_precip_mm_sum"] = float(np.sum(vals))
        stab = (launch_stability or {}).get(scenario, {})
        row["launch_bulk_ri"] = stab.get("stability_ri")
        row["launch_lapse_rate"] = stab.get("lapse_rate")
        records.append(row)

    summary = []
    for key, label, unit in WEATHER_REL_FIELDS:
        raw_vals = [x.get(key) for x in sampled if isinstance(x.get(key), (int, float))]
        vals, rejected = _clean_relation_weather(raw_vals, key)
        if not vals.size:
            continue
        if key == "wind_direction":
            mean, std, median = _circular_weather_stats(vals)
        else:
            mean, std, median = float(np.mean(vals)), float(np.std(vals)), float(np.median(vals))
        summary.append({"key": key, "variable": label, "unit": unit, "n": len(vals),
                        "outliers_removed": rejected,
                        "mean": mean, "std": std, "median": median,
                        "mean_pm_std": f"{mean:.4g} +/- {std:.4g}",
                        "median_pm_std": f"{median:.4g} +/- {std:.4g}"})

    predictors = [(f"wx_{key}_mean", f"Along-{kind} mean {label} ({unit})")
                  for key, label, unit in WEATHER_REL_FIELDS]
    predictors += [("wx_precip_mm_sum", "Along-path cumulative precipitation (mm)"),
                   ("launch_bulk_ri", "Launch atmospheric stability — Bulk Ri"),
                   ("launch_lapse_rate", "Launch environmental lapse rate (K/km)")]
    if kind == "dispersion":
        outcomes = [("reached", f"Reached {country} (0/1)"),
                    ("arrival_h", "First arrival (h)"),
                    ("coverage_area_km2", "Plume area (km2)"),
                    ("max_air_global", "Global max air concentration"),
                    ("max_dep_global", "Global max ground deposition"),
                    ("max_dose_global_msv", "Global max effective dose (mSv)"),
                    ("max_air_receptor", f"Max air concentration in {country}"),
                    ("max_dep_receptor", f"Max ground deposition in {country}"),
                    ("max_dose_receptor_msv", f"Max effective dose in {country} (mSv)")]
    else:
        outcomes = [("reached", f"Reached {country} (0/1)"),
                    ("arrival_h", "First arrival (h)"),
                    ("net_distance_km", "Net transport distance (km)"),
                    ("path_length_km", "Trajectory path length (km)"),
                    ("mean_height_m", "Mean trajectory height (m)"),
                    ("max_height_m", "Maximum trajectory height (m)"),
                    ("endpoint_receptor_km", "Endpoint distance to receptor (km)")]
    try:
        corr = weather_dispersion_correlation(
            records, predictors=predictors, outcomes=outcomes,
            title=f"Weather throughout {kind} ↔ accident outputs")
    except Exception as exc:
        corr = {"ok": False, "error": str(exc)}

    effects = []
    yes = [r for r in records if r.get("reached") == 1]
    no = [r for r in records if r.get("reached") == 0]
    for key, label, unit in WEATHER_REL_FIELDS:
        field = f"wx_{key}_mean"
        a = np.asarray([r.get(field) for r in yes if isinstance(r.get(field), (int, float))], float)
        b = np.asarray([r.get(field) for r in no if isinstance(r.get(field), (int, float))], float)
        if not a.size or not b.size:
            continue
        pooled = math.sqrt(max(((len(a) - 1) * np.var(a) + (len(b) - 1) * np.var(b)) /
                               max(len(a) + len(b) - 2, 1), 0.0))
        effects.append({"variable": label, "unit": unit, "reached_mean": float(np.mean(a)),
                        "not_reached_mean": float(np.mean(b)),
                        "cohens_d": ((float(np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else None),
                        "n_reached": len(a), "n_not_reached": len(b)})
    effects.sort(key=lambda x: -abs(x.get("cohens_d") or 0.0))

    trend = []
    dated = [r for r in records if r.get("start_dt")]
    if dated:
        x = [(r["start_dt"] - min(d["start_dt"] for d in dated)).total_seconds() / 86400.0
             for r in dated]
        for key, label in outcomes:
            y = [r.get(key) for r in dated]
            pair = _correlation_pair_stats(x, y)
            if pair["r"] is not None:
                trend.append({"outcome": label, "pearson_r": pair["r"],
                              "pearson_p": pair["p"],
                              "pearson_p_text": pair["p_text"],
                              "spearman_rho": pair["rho"],
                              "spearman_p": pair["rho_p"],
                              "spearman_p_text": pair["rho_p_text"],
                              "spearman_p_method": pair["rho_p_method"],
                              "n": pair["n"]})
        pearson_q = _benjamini_hochberg([row.get("pearson_p") for row in trend])
        spearman_q = _benjamini_hochberg([row.get("spearman_p") for row in trend])
        for row, pq, sq in zip(trend, pearson_q, spearman_q):
            row["pearson_q_fdr"] = pq
            row["spearman_q_fdr"] = sq
            row["spearman_q_text"] = _p_value_text(
                sq, math.log10(sq) if sq is not None and sq > 0 else None)
            row["supported"] = bool(sq is not None and sq < 0.05)
        trend.sort(key=lambda row: (not row["supported"],
                                    -abs(row.get("spearman_rho") or 0.0)))
    png = _weather_relation_plot(records, kind, country)
    clean_records = []
    for row in records:
        clean = {k: v for k, v in row.items() if k != "start_dt"}
        clean_records.append(clean)
    return {"ok": bool(sampled), "kind": kind, "country": country,
            "method": ("plume concentration-weighted centroid at every output frame"
                       if kind == "dispersion" else "every HYSPLIT parcel position and parcel time"),
            "weather_source": "ERA5 2-D nearest grid; launch Ri/lapse rate from ERA5 3-D when available",
            "n_weather_points": len(sampled), "n_scenarios": len(records),
            "sampling_efficiency": sampling_efficiency,
            "missing_months": sorted(set(missing_months)), "summary": summary,
            "records": clean_records, "effects": effects, "date_trends": trend,
            "corr": corr,
            "fig": ("data:image/png;base64," + base64.b64encode(png).decode() if png else None),
            "error": (None if sampled else "No matching ERA5 weather was found along the paths.")}


def save_iterative_outcomes_csv(path, weather_relation):
    """Save the detailed, dashboard-hidden iterative outcome records."""
    records = (weather_relation or {}).get("records") or []
    if not records:
        return False
    import csv
    preferred = ["start_utc", "scenario", "weather_points", "reached", "arrival_h"]
    all_keys = {key for row in records for key in row}
    keys = [key for key in preferred if key in all_keys]
    keys += sorted(all_keys.difference(keys))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh); writer.writerow(keys)
        for row in records:
            values = []
            for key in keys:
                value = row.get(key)
                if isinstance(value, (dict, list, tuple)):
                    value = json.dumps(_json_safe(value), ensure_ascii=False)
                values.append(value)
            writer.writerow(values)
    return True


# ---- weather <-> dispersion correlation (multi-dispersion ensemble) ----
CORR_PREDICTORS = [("speed", "Wind speed (m/s)"),
                   ("align", "Wind misalignment to MY (°)"),
                   ("dir_std", "Wind-dir variability (°)"),
                   ("blh", "Boundary-layer height (m)"),
                   ("precip", "Source precip (mm)"),
                   ("stability_ri", "Atmospheric stability — Bulk Ri")]
CORR_OUTCOMES = [("reached", "Reached MY (0/1)"),
                 ("n_districts", "Districts affected"),
                 ("max_conc", "Max air conc."),
                 ("max_dep", "Max deposition"),
                 ("max_tot", "Max total mass")]

TRAJ_CORR_PREDICTORS = [
    ("speed", "Launch wind speed (m/s)"),
    ("wind_align", "Wind misalignment to receptor (°)"),
    ("temp_c", "Launch 2-m temperature (°C)"),
    ("blh", "Launch boundary-layer height (m)"),
    ("ustar", "Launch friction velocity u* (m/s)"),
    ("precip", "Launch precipitation (mm)"),
    ("stability_ri", "Atmospheric stability — Bulk Ri"),
]
TRAJ_CORR_OUTCOMES = [
    ("net_distance_km", "Net transport distance (km)"),
    ("path_length_km", "Trajectory path length (km)"),
    ("mean_height_m", "Mean trajectory height (m)"),
    ("max_height_m", "Maximum trajectory height (m)"),
    ("endpoint_receptor_km", "Endpoint distance to receptor (km)"),
    ("receptor_alignment", "Trajectory alignment to receptor (-1 to 1)"),
]


def _rankdata(a):
    a = np.asarray(a, dtype=float); n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=float); ranks[order] = np.arange(1, n + 1)
    sa = a[order]; i = 0
    while i < n:                       # average tied ranks
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def _pearson_details(x, y):
    """Pearson r with a numerically stable two-sided Fisher-z p-value.

    ``log10_p`` is retained because a valid p-value can be smaller than the
    minimum positive IEEE-754 float and must not be displayed as zero.
    """
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y); x = x[m]; y = y[m]; n = int(len(x))
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None, n, None
    r = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(r):
        return None, None, n, None
    p = None; log10_p = None
    if n >= 4:
        rc = max(min(r, 0.999999), -0.999999)
        z = math.atanh(rc); se = 1.0 / math.sqrt(n - 3)      # Fisher-z two-sided p
        z_score = abs(z / se)
        try:
            from scipy.special import log_ndtr
            log_p = math.log(2.0) + float(log_ndtr(-z_score))
        except Exception:
            raw = math.erfc(z_score / math.sqrt(2.0))
            log_p = math.log(raw) if raw > 0 else -math.inf
        log10_p = log_p / math.log(10.0) if math.isfinite(log_p) else -math.inf
        p = math.exp(log_p) if log_p > math.log(np.nextafter(0.0, 1.0)) else 0.0
    return r, p, n, log10_p


def _pearson(x, y):
    r, p, n, _log10_p = _pearson_details(x, y)
    return r, p, n


def _p_value_text(p, log10_p=None):
    """Human-readable p without rounding a small non-zero value to 0.000."""
    if p is None:
        return None
    if p >= 1e-4:
        return f"{p:.6f}".rstrip("0").rstrip(".")
    if p > 0:
        return f"{p:.4e}"
    if log10_p is not None and math.isfinite(log10_p):
        exponent = int(math.floor(log10_p))
        mantissa = 10.0 ** (log10_p - exponent)
        return f"{mantissa:.4f}e{exponent:+d}"
    return "<1e-300"


def _spearman_permutation_p(x, y, observed, resamples=1999):
    """Reproducible two-sided randomisation p-value for Spearman rho.

    Ranking is done once, then the ranked response is permuted in vectorised
    batches.  The +1 correction means a Monte-Carlo p-value is never reported
    as zero.
    """
    from scipy.stats import rankdata
    rx = np.asarray(rankdata(x), dtype=float); ry = np.asarray(rankdata(y), dtype=float)
    rx -= rx.mean(); ry -= ry.mean()
    denominator = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denominator <= 0:
        return None
    rng = np.random.default_rng(20260729)
    exceed = 0; completed = 0; n = int(rx.size)
    while completed < int(resamples):
        batch = min(256, int(resamples) - completed)
        permutations = np.vstack([rng.permutation(n) for _ in range(batch)])
        simulated = np.abs(ry[permutations] @ rx / denominator)
        exceed += int(np.count_nonzero(simulated >= abs(float(observed)) - 1e-15))
        completed += batch
    return float((exceed + 1) / (int(resamples) + 1))


def _correlation_pair_stats(x, y):
    """Two-sided Pearson inference plus robust monotonic Spearman inference."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y); x = x[valid]; y = y[valid]
    n = int(x.size)
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"r": None, "p": None, "p_text": None, "p_log10": None,
                "ci_low": None, "ci_high": None, "rho": None,
                "rho_p": None, "rho_p_text": None,
                "rho_p_method": "unavailable", "n": n}
    try:
        from scipy import stats
        pearson = stats.pearsonr(x, y)
        r = float(pearson.statistic); p = float(pearson.pvalue)
        try:
            ci = pearson.confidence_interval(confidence_level=0.95)
            ci_low = float(ci.low); ci_high = float(ci.high)
        except Exception:
            ci_low = ci_high = None
        spearman = stats.spearmanr(x, y, nan_policy="omit", alternative="two-sided")
        rho = float(spearman.statistic)
        if n < 500:
            rho_p = _spearman_permutation_p(x, y, rho)
            rho_p_method = "Monte-Carlo permutation (1,999 resamples)"
        else:
            rho_p = float(spearman.pvalue)
            rho_p_method = "asymptotic two-sided"
    except Exception:
        r, p, _n, log10_p = _pearson_details(x, y)
        rho = _spearman(x, y); rho_p = None; rho_p_method = "unavailable"
        ci_low = ci_high = None
    if not np.isfinite(r):
        r = p = None
    if rho is not None and not np.isfinite(rho):
        rho = rho_p = None
    log10_p = (math.log10(p) if p is not None and p > 0 else
               (log10_p if "log10_p" in locals() else None))
    return {"r": r, "p": p, "p_text": _p_value_text(p, log10_p),
            "p_log10": log10_p, "ci_low": ci_low, "ci_high": ci_high,
            "rho": rho, "rho_p": rho_p,
            "rho_p_text": _p_value_text(rho_p, math.log10(rho_p)
                                         if rho_p is not None and rho_p > 0 else None),
            "rho_p_method": rho_p_method,
            "n": n}


def _benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values (FDR q-values), preserving None."""
    out = [None] * len(p_values)
    valid = [(i, float(p)) for i, p in enumerate(p_values)
             if isinstance(p, (int, float)) and np.isfinite(p)]
    if not valid:
        return out
    ordered = sorted(valid, key=lambda item: item[1]); m = len(ordered)
    adjusted = [0.0] * m; running = 1.0
    for rank_index in range(m - 1, -1, -1):
        rank = rank_index + 1
        running = min(running, ordered[rank_index][1] * m / rank)
        adjusted[rank_index] = min(max(running, 0.0), 1.0)
    for (original_index, _p), q in zip(ordered, adjusted):
        out[original_index] = q
    return out


def _spearman(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y); x = x[m]; y = y[m]; n = int(len(x))
    if n < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    r, _, _ = _pearson(_rankdata(x), _rankdata(y))
    return r


def weather_dispersion_correlation(records, predictors=CORR_PREDICTORS,
                                   outcomes=CORR_OUTCOMES,
                                   title="Weather ↔ dispersion correlation"):
    """Screen weather–model-output associations across iterative simulations.

    Spearman rho is primary because dispersion outputs are commonly skewed,
    zero-heavy and not necessarily linearly related to weather. Pearson r and
    its confidence interval remain as a linear sensitivity check.
    """
    raw_record_count = len(records)
    # Multiple meteorological archives for the same NPP/start date are ensemble
    # members, not independent observations. Average them before inference to
    # avoid artificially inflating n and producing over-confident p-values.
    unit_groups = {}
    passthrough = []
    for index, rec in enumerate(records):
        unit = rec.get("analysis_unit")
        if unit:
            unit_groups.setdefault(str(unit), []).append(rec)
        else:
            passthrough.append((index, rec))
    if unit_groups:
        collapsed = []
        numeric_keys = [key for key, _label in (predictors + outcomes)]
        for unit, members in unit_groups.items():
            row = {"analysis_unit": unit, "n_ensemble_members": len(members)}
            for metadata in ("npp", "accident_date"):
                row[metadata] = members[0].get(metadata)
            for key in numeric_keys:
                values = [float(member[key]) for member in members
                          if isinstance(member.get(key), (int, float)) and
                          np.isfinite(member.get(key))]
                row[key] = float(np.mean(values)) if values else None
            collapsed.append(row)
        records = collapsed + [rec for _index, rec in passthrough]
        if raw_record_count > len(records):
            outcomes = [(key, ("Receptor reach fraction across met members"
                               if key == "reached" else label))
                        for key, label in outcomes]
    if len(records) < 4:
        return {"ok": False, "error": f"Not enough runs for correlation "
                f"(have {len(records)}, need >= 4)."}
    source_count = len({str(rec.get("npp")) for rec in records if rec.get("npp")})
    cols = {k: [rec.get(k) for rec in records] for k, _ in (predictors + outcomes)}
    R = []; table = []
    for pk, pl in predictors:
        row = []
        for ok, ol in outcomes:
            stats = _correlation_pair_stats(cols[pk], cols[ok])
            r = stats["r"]; row.append(stats["rho"])
            table.append({"pred": pl, "pred_key": pk, "out": ol, "out_key": ok,
                          "r": (round(r, 3) if r is not None else None),
                          "p": stats["p"], "p_log10": stats["p_log10"],
                          "p_text": stats["p_text"],
                          "ci_low": stats["ci_low"], "ci_high": stats["ci_high"],
                          "rho": (round(stats["rho"], 3)
                                  if stats["rho"] is not None else None),
                          "rho_p": stats["rho_p"],
                          "rho_p_text": stats["rho_p_text"],
                          "rho_p_method": stats["rho_p_method"],
                          "n": stats["n"]})
        R.append(row)
    q_values = _benjamini_hochberg([item.get("p") for item in table])
    rho_q_values = _benjamini_hochberg([item.get("rho_p") for item in table])
    for item, q_value, rho_q_value in zip(table, q_values, rho_q_values):
        item["q_fdr"] = q_value
        item["q_text"] = _p_value_text(q_value, math.log10(q_value)
                                       if q_value is not None and q_value > 0 else None)
        item["sig_raw"] = bool(item.get("p") is not None and item["p"] < 0.05)
        item["pearson_sig_fdr"] = bool(q_value is not None and q_value < 0.05)
        item["rho_q_fdr"] = rho_q_value
        item["rho_q_text"] = _p_value_text(
            rho_q_value, math.log10(rho_q_value)
            if rho_q_value is not None and rho_q_value > 0 else None)
        item["spearman_sig_raw"] = bool(
            item.get("rho_p") is not None and item["rho_p"] < 0.05)
        item["sig"] = bool(rho_q_value is not None and rho_q_value < 0.05)
        same_direction = (item.get("r") is not None and item.get("rho") is not None and
                          item["r"] * item["rho"] > 0)
        item["robust"] = bool(item["sig"] and item["pearson_sig_fdr"] and
                              same_direction and item["n"] >= 10)
        magnitude = abs(item.get("rho") or 0.0)
        item["effect_magnitude"] = ("strong" if magnitude >= 0.70 else
                                    "moderate" if magnitude >= 0.50 else
                                    "weak" if magnitude >= 0.30 else "very weak")
        item["closely_related"] = bool(
            item["robust"] and abs(item.get("r") or 0.0) >= 0.50 and magnitude >= 0.50)
        item["evidence"] = ("close & robust" if item["closely_related"] else
                            "robust, smaller effect" if item["robust"] else
                            "Spearman FDR-supported" if item["sig"] else
                            "raw p only" if item["spearman_sig_raw"] else
                            "not supported")
    ranked = sorted([t for t in table if t["r"] is not None],
                    key=lambda t: (not t["closely_related"], not t["robust"],
                                   not t["sig"], -abs(t.get("rho") or 0.0)))
    pred_labels = [pl for _, pl in predictors]; out_labels = [ol for _, ol in outcomes]
    heat = RD.plot_corr_heatmap(pred_labels, out_labels, R,
                                title=title + " — Spearman ρ")
    scatters = []
    for t in ranked[:2]:
        png = RD.plot_corr_scatter(cols[t["pred_key"]], cols[t["out_key"]],
                                   t["pred"], t["out"], t["r"], t["rho"])
        scatters.append({"title": t["pred"] + " vs " + t["out"],
                         "fig": "data:image/png;base64," + base64.b64encode(png).decode()})
    return {"ok": True, "n": len(records), "n_raw": raw_record_count,
            "n_sources": source_count, "table": table, "ranked": ranked[:6],
            "pred_labels": pred_labels, "out_labels": out_labels, "R": R,
            "inference": {"primary_effect": "Spearman rho (monotonic association)",
                          "primary_test": "permutation p for n < 500; asymptotic p otherwise",
                          "pearson_test": "SciPy pearsonr exact two-sided p-value",
                          "pearson_ci": "95% Fisher-transformation confidence interval",
                          "multiplicity": "separate Benjamini-Hochberg FDR correction for all Spearman and Pearson predictor-outcome pairs",
                          "alpha": 0.05, "minimum_n_for_robust_label": 10,
                          "close_effect_rule": "absolute Spearman rho and Pearson r both >= 0.50",
                          "analysis_unit": "one NPP and accident start date; meteorological ensemble members are averaged",
                          "scope": "screening association, not causal attribution",
                          "warning": "Closely spaced dates and NPPs under the same synoptic system can be correlated; interpret q-values together with effect size, confidence interval and physical plausibility."},
            "heatmap": "data:image/png;base64," + base64.b64encode(heat).decode(),
            "scatters": scatters}


def trajectory_weather_correlation(rows_by_traj, starts, labels,
                                   src_lat, src_lon, receptor_country="Malaysia",
                                   weather=None):
    """Join each launch-time weather sample to numeric outputs of its trajectory."""
    tgt = CAPITALS.get(receptor_country, MALAYSIA_TARGET)
    receptor_bearing = RD.bearing_deg(src_lat, src_lon, tgt[0], tgt[1])
    if weather is None:
        weather = source_weather_at_times(starts.values(), src_lat, src_lon,
                                          include_stability=True)
    records = []
    for tid, seq0 in rows_by_traj.items():
        launch = starts.get(tid)
        wx = weather.get(launch)
        if not wx:
            continue
        seq = sorted(seq0, key=lambda r: abs(float(r.get("age_h", 0.0))))
        if len(seq) < 2:
            continue
        path_km = 0.0
        for a, b in zip(seq[:-1], seq[1:]):
            path_km += RD.haversine_km(a["latitude"], a["longitude"],
                                       b["latitude"], b["longitude"])
        end = seq[-1]
        net_km = RD.haversine_km(src_lat, src_lon,
                                 end["latitude"], end["longitude"])
        bearing_info = TC.endpoint_mean_transport_bearing(seq)
        traj_bearing = (float(bearing_info["bearing_deg"])
                        if bearing_info["bearing_deg"] is not None
                        else RD.bearing_deg(src_lat, src_lon,
                                            end["latitude"], end["longitude"]))
        heights = [float(r.get("elevation_m", 0.0)) for r in seq]
        records.append({
            "trajectory": tid,
            "start_utc": launch.strftime("%Y-%m-%d %H:%M") if launch else None,
            "cluster": labels.get(tid),
            **wx,
            "wind_align": RD.ang_diff(wx["to_dir"], receptor_bearing),
            "net_distance_km": net_km,
            "path_length_km": path_km,
            "mean_height_m": float(np.mean(heights)),
            "max_height_m": max(heights),
            "endpoint_receptor_km": RD.haversine_km(
                end["latitude"], end["longitude"], tgt[0], tgt[1]),
            "receptor_alignment": math.cos(math.radians(
                RD.ang_diff(traj_bearing, receptor_bearing))),
        })
    corr = weather_dispersion_correlation(
        records, predictors=TRAJ_CORR_PREDICTORS, outcomes=TRAJ_CORR_OUTCOMES,
        title=f"Launch weather ↔ trajectory outputs ({receptor_country} receptor)")
    return corr, records


def district_passage_distance_analysis(districts, centroids, dist_hit, n_runs,
                                       src_lat, src_lon, source_name,
                                       threshold_frac=1e-3):
    """Relate district plume-passage frequency to source→GADM-centroid distance."""
    if not districts or not centroids or n_runs <= 0:
        return {"ok": False, "error": "Malaysian district data are unavailable."}, [], None
    rows = []
    for i, district in enumerate(districts):
        cy, cx = centroids[i]
        passages = int(dist_hit.get(i, 0))
        rows.append({"district": district["name"], "state": district["state"],
                     "centroid_lat": round(float(cy), 5),
                     "centroid_lon": round(float(cx), 5),
                     "distance_km": round(RD.haversine_km(src_lat, src_lon, cy, cx), 3),
                     "passages": passages, "n_runs": int(n_runs),
                     "frequency_denominator": int(n_runs),
                     "frequency": passages / float(n_runs)})
    x = [r["distance_km"] for r in rows]
    y = [r["frequency"] for r in rows]
    r_all, p_all, n_all = _pearson(x, y)
    rho_all = _spearman(x, y)
    affected = [r for r in rows if r["passages"] > 0]
    xa = [r["distance_km"] for r in affected]
    ya = [r["frequency"] for r in affected]
    r_aff, p_aff, n_aff = _pearson(xa, ya)
    rho_aff = _spearman(xa, ya)
    total_weight = sum(y)
    weighted_distance = (sum(a * b for a, b in zip(x, y)) / total_weight
                         if total_weight > 0 else None)
    slope_pp_1000km = None
    if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        slope_pp_1000km = float(np.polyfit(np.asarray(x), np.asarray(y) * 100.0, 1)[0] * 1000.0)
    if rho_all is None:
        interpretation = "No distance relationship can be estimated because passage frequency has no variation."
    elif rho_all <= -0.3:
        interpretation = "Passage frequency generally decreases as source-to-district distance increases."
    elif rho_all >= 0.3:
        interpretation = "Passage frequency generally increases across the sampled district-distance range."
    else:
        interpretation = "The monotonic relationship between distance and passage frequency is weak."
    nearest = min(affected, key=lambda r: r["distance_km"]) if affected else None
    farthest = max(affected, key=lambda r: r["distance_km"]) if affected else None
    analysis = {
        "ok": True, "n_districts": len(rows), "n_affected": len(affected),
        "all": {"pearson_r": round(r_all, 4) if r_all is not None else None,
                "pearson_p": round(p_all, 6) if p_all is not None else None,
                "spearman_rho": round(rho_all, 4) if rho_all is not None else None,
                "n": n_all},
        "affected_only": {"pearson_r": round(r_aff, 4) if r_aff is not None else None,
                          "pearson_p": round(p_aff, 6) if p_aff is not None else None,
                          "spearman_rho": round(rho_aff, 4) if rho_aff is not None else None,
                          "n": n_aff},
        "weighted_mean_distance_km": (round(weighted_distance, 1)
                                      if weighted_distance is not None else None),
        "slope_percentage_points_per_1000km": (round(slope_pp_1000km, 3)
                                                if slope_pp_1000km is not None else None),
        "nearest_affected": nearest, "farthest_affected": farthest,
        "interpretation": interpretation,
        "threshold_pct": round(float(threshold_frac) * 100.0, 6),
        "distance_definition": "Great-circle distance from source to GADM level-2 district centroid",
    }
    png = RD.plot_district_frequency_vs_distance(rows, source_name)
    return analysis, rows, png


def _stored_erms_layout_path(layout_id):
    """Return a validated JSON path inside the persistent ERMS-layout archive."""
    layout_id = str(layout_id or "").strip()
    if not layout_id or os.path.basename(layout_id) != layout_id:
        return None
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.json", layout_id):
        return None
    root = os.path.realpath(ERMS_LAYOUT_DIR)
    path = os.path.realpath(os.path.join(root, layout_id))
    try:
        return path if os.path.commonpath([root, path]) == root else None
    except ValueError:
        return None


def load_stored_erms_layout(layout_id):
    path = _stored_erms_layout_path(layout_id)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            row = json.load(fh)
    except (OSError, ValueError, TypeError):
        return None
    stations = []
    for station in row.get("stations") or []:
        try:
            lat = float(station["lat"]); lon = float(station["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        stations.append({"name": str(station.get("name") or "Stored ERMS"),
                         "state": str(station.get("state") or ""),
                         "lat": lat, "lon": lon})
    if not stations:
        return None
    row["stations"] = stations
    row["id"] = os.path.basename(path)
    return row


def list_stored_erms_layouts():
    os.makedirs(ERMS_LAYOUT_DIR, exist_ok=True)
    rows = []
    for entry in os.scandir(ERMS_LAYOUT_DIR):
        if not entry.is_file() or not entry.name.lower().endswith(".json"):
            continue
        layout = load_stored_erms_layout(entry.name)
        if not layout:
            continue
        rows.append({
            "id": entry.name, "name": layout.get("name") or entry.name,
            "created_utc": layout.get("created_utc"),
            "source_kind": layout.get("source_kind"),
            "source_run": layout.get("source_run"),
            "strategy": layout.get("strategy"),
            "lock_existing": bool(layout.get("lock_existing")),
            "coverage_radius_km": layout.get("coverage_radius_km", 100.0),
            "n_stations": len(layout.get("stations") or [])})
    rows.sort(key=lambda row: str(row.get("created_utc") or ""), reverse=True)
    return {"root": ERMS_LAYOUT_DIR, "layouts": rows}


def store_cached_erms_layout(layout_name, source_kind="consensus"):
    last = _MULTI_CACHE.get("last") or {}
    risk_opt = last.get("risk_opt") or {}
    robustness = last.get("erms_robustness") or {}
    source_kind = "primary" if str(source_kind).lower() == "primary" else "consensus"
    if source_kind == "consensus":
        raw_stations = robustness.get("consensus_suggestions") or []
        stations = [{"name": row.get("site"), "state": row.get("state"),
                     "lat": row.get("lat"), "lon": row.get("lon")}
                    for row in raw_stations]
        coverage = robustness.get("consensus_coverage_radius_km")
        configs = robustness.get("rows") or []
        if configs:
            saved_weights = {
                "alpha": float(np.mean([row.get("alpha", 0.0) for row in configs])),
                "beta": float(np.mean([row.get("beta", 0.0) for row in configs])),
                "gamma": float(np.mean([row.get("gamma", 0.0) for row in configs])),
                "include_j3": bool(robustness.get("include_j3", True))}
        else:
            saved_weights = dict(risk_opt.get("weights") or {})
    else:
        raw_stations = last.get("suggested") or []
        stations = [{"name": row.get("name"), "state": row.get("state"),
                     "lat": row.get("lat"), "lon": row.get("lon")}
                    for row in raw_stations]
        coverage = (risk_opt.get("weights") or {}).get("R_c")
        saved_weights = dict(risk_opt.get("weights") or {})
    stations = [row for row in stations
                if row.get("name") and row.get("lat") is not None and row.get("lon") is not None]
    if not stations:
        return {"error": "The selected result contains no ERMS station to store."}
    clean_name = str(layout_name or "").strip() or f"ERMS layout {datetime.datetime.now():%Y-%m-%d %H%M}"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_name).strip("_")[:70] or "erms_layout"
    created = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    layout_id = f"{created:%Y%m%dT%H%M%SZ}_{slug}.json"
    weights = saved_weights
    payload = {
        "version": 1, "id": layout_id, "name": clean_name,
        "created_utc": created.isoformat().replace("+00:00", "Z"),
        "source_kind": source_kind, "source_run": last.get("tag"),
        "strategy": risk_opt.get("strategy"),
        "strategy_label": risk_opt.get("strategy_label"),
        "lock_existing": bool(risk_opt.get("n_locked_existing", 0)),
        "coverage_radius_km": float(coverage or 100.0),
        "d_min_km": float(weights.get("d_min", 100.0)),
        "include_j3": bool(weights.get("include_j3", True)),
        "weights": {"alpha": float(weights.get("alpha", .5)),
                    "beta": float(weights.get("beta", .4)),
                    "gamma": float(weights.get("gamma", .1))},
        "stations": stations}
    os.makedirs(ERMS_LAYOUT_DIR, exist_ok=True)
    path = os.path.join(ERMS_LAYOUT_DIR, layout_id)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return {"ok": True, "layout": {"id": layout_id, "name": clean_name,
            "n_stations": len(stations), "coverage_radius_km": payload["coverage_radius_km"],
            "source_kind": source_kind}, "folder": ERMS_LAYOUT_DIR}


def list_multi_dispersion_txt_archives():
    """List NPP/met CDUMP archives, including the former NPP/CDUMP layout."""
    import re
    root = os.path.join(DISP_OUT, "Multi_Dispersion_TXT")
    out = []
    if not os.path.isdir(root):
        return {"ok": True, "root": root, "archives": out}

    def add(npp, met, relative, cdump_dir):
        stamps = []
        for item in os.scandir(cdump_dir):
            match = re.fullmatch(r"(\d{8})_(\d{2})\.txt", item.name) if item.is_file() else None
            if match:
                stamps.append(match.group(1) + match.group(2))
        if stamps:
            stamps.sort()
            out.append({"name": npp, "met": met, "folder": relative.replace("\\", "/"),
                        "label": f"{npp} / {met}", "count": len(stamps),
                        "start": stamps[0], "end": stamps[-1]})

    for npp in os.scandir(root):
        if not npp.is_dir():
            continue
        legacy = os.path.join(npp.path, "CDUMP")
        if os.path.isdir(legacy):
            add(npp.name, "Legacy", npp.name, legacy)
        for met in os.scandir(npp.path):
            cdump_dir = os.path.join(met.path, "CDUMP") if met.is_dir() else ""
            if met.is_dir() and met.name not in ("CDUMP", "Cumulative Dose",
                                                  "Rate Effective Dose") \
                    and os.path.isdir(cdump_dir):
                add(npp.name, met.name, os.path.join(npp.name, met.name), cdump_dir)
    out.sort(key=lambda row: (row["name"].lower(), row["met"].lower()))
    return {"ok": True, "root": root, "archives": out}


def read_archived_cumulative_dose(path, districts=None, bbox=None, include_grid=False,
                                  district_assigner=None):
    """Read cumulative-dose TXT with a vectorised numeric path and safe fallback."""
    lats = []; lons = []; doses = []
    header_index = None
    archive_start_utc = None
    dose_record_utc = None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line_index, line in enumerate(fh):
                low = line.lower()
                if low.startswith("# start utc:"):
                    raw_start = line.split(":", 1)[1].strip()
                    try:
                        archive_start_utc = datetime.datetime.strptime(
                            raw_start, "%Y-%m-%d %H:%M")
                    except ValueError:
                        archive_start_utc = None
                if "lat" in low and "lon" in low and "dose" in low:
                    header_index = line_index
                    continue
                if header_index is not None and line_index > header_index:
                    parts = line.split()
                    if len(parts) >= 7 and parts[0].isdigit():
                        try:
                            dose_record_utc = datetime.datetime(
                                int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
                        except (TypeError, ValueError):
                            dose_record_utc = None
                        break
                if header_index is None and line_index > 30:
                    break
        if header_index is not None:
            arr = np.loadtxt(path, dtype=np.float64, skiprows=header_index + 1,
                             usecols=(4, 5, 6), ndmin=2)
            if arr.size:
                lats = arr[:, 0]; lons = arr[:, 1]
                doses = np.maximum(np.nan_to_num(arr[:, 2], nan=0.0,
                                                  posinf=0.0, neginf=0.0), 0.0)
    except Exception:
        lats = []; lons = []; doses = []
    if len(doses) == 0:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 7 or not parts[0].isdigit():
                    continue
                try:
                    lats.append(float(parts[4])); lons.append(float(parts[5]))
                    doses.append(max(float(parts[6]), 0.0))
                except (TypeError, ValueError):
                    continue
    if len(doses) == 0:
        return {"error": "Cumulative-dose archive contains no readable grid rows."}
    district_max = {}
    if districts:
        assigner = district_assigner or (lambda la, lo: DIST.assign_points(la, lo, districts))
        for value, di in zip(doses, assigner(lats, lons)):
            if di >= 0:
                district_max[di] = max(district_max.get(di, 0.0), value)
    la_arr = np.asarray(lats, float); lo_arr = np.asarray(lons, float)
    dose_arr = np.asarray(doses, float)
    if bbox:
        receptor_mask = ((la_arr >= bbox[0]) & (la_arr <= bbox[1]) &
                         (lo_arr >= bbox[2]) & (lo_arr <= bbox[3]))
        receptor_max = float(dose_arr[receptor_mask].max()) if receptor_mask.any() else 0.0
    else:
        receptor_max = None
    result = {"ok": True, "district_max": district_max, "global_max": max(doses),
              "receptor_max": receptor_max,
              "archive_start_utc": (archive_start_utc.strftime("%Y-%m-%d %H:%M")
                                     if archive_start_utc else None),
              "record_utc": (dose_record_utc.strftime("%Y-%m-%d %H:%M")
                             if dose_record_utc else None)}
    if include_grid:
        result.update({"lats": lats, "lons": lons, "doses": doses})
    return result


def render_multi_cumulative_dose_map(scenario_id):
    """Render one selected cumulative-dose TXT without caching its grid in RAM."""
    last = _MULTI_CACHE.get("last") or {}
    scenario = next((row for row in last.get("dose_scenarios", [])
                     if row.get("id") == str(scenario_id)), None)
    if not scenario:
        return {"error": "Selected cumulative-dose scenario is not available."}
    path = os.path.realpath(str(scenario.get("path") or ""))
    allowed = os.path.realpath(DISP_OUT)
    try:
        inside = os.path.commonpath([allowed, path]) == allowed
    except ValueError:
        inside = False
    if not inside or not os.path.isfile(path):
        return {"error": "The cumulative-dose TXT file no longer exists."}
    parsed = read_archived_cumulative_dose(path, include_grid=True)
    if not parsed.get("ok"):
        return parsed
    peak = float(parsed.get("global_max") or 0.0)
    title = (f"Cumulative effective dose: {scenario.get('npp', last.get('name', 'NPP'))} "
             f"→ {last.get('country', 'Malaysia')}\n{scenario.get('start_utc', '')} UTC | "
             f"{scenario.get('met', '')} | maximum {peak:.4g} mSv")
    png = RD.plot_cumulative_dose_activity(
        parsed["lats"], parsed["lons"], parsed["doses"],
        last.get("src", (0.0, 0.0)), last.get("tgt", MALAYSIA_TARGET),
        scenario.get("npp", last.get("name", "NPP")), last.get("country", "Malaysia"),
        title=title, subtitle="Selected cumulative-dose TXT", alpha=0.01)
    return {"ok": True, "png": png}


def read_archived_district_rate_series(path, district):
    """Stream one archived DG ASCII and reduce it to district peak rate per UTC frame.

    Archived con2asc DG values are REM/h components.  This follows the existing
    dose pipeline conversion (sum positive components x 10 -> mSv/h), then
    converts mSv/h x 1000 -> microSv/h for the interactive chart.
    """
    if not district:
        return {"error": "A valid Malaysian district is required."}
    x0, y0, x1, y1 = [float(v) for v in district["bbox"]]
    all_times = set(); frame_max = {}
    chunk_lat = []; chunk_lon = []; chunk_rate = []; chunk_time = []
    header_found = False; value_start = 6

    def flush_chunk():
        if not chunk_lat:
            return
        assigned = DIST.assign_points_fast(
            np.asarray(chunk_lat, float), np.asarray(chunk_lon, float), [district])
        for index in np.flatnonzero(assigned == 0):
            stamp = chunk_time[int(index)]; value = float(chunk_rate[int(index)])
            if value > frame_max.get(stamp, 0.0):
                frame_max[stamp] = value
        chunk_lat.clear(); chunk_lon.clear(); chunk_rate.clear(); chunk_time.clear()

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                upper = [token.upper() for token in parts]
                if not header_found and "YEAR" in upper and "LAT" in upper and "LON" in upper:
                    value_start = max(upper.index("LAT"), upper.index("LON")) + 1
                    header_found = True
                    continue
                if not header_found or len(parts) <= value_start or not parts[0].lstrip("+-").isdigit():
                    continue
                try:
                    year, month, day, hour = [int(float(parts[i])) for i in range(4)]
                    if year < 100:
                        year += 2000
                    stamp = datetime.datetime(year, month, day, hour)
                    lat = float(parts[4]); lon = float(parts[5])
                except (ValueError, TypeError, OverflowError):
                    continue
                all_times.add(stamp)
                if lat < y0 or lat > y1 or lon < x0 or lon > x1:
                    continue
                try:
                    # REM/h -> mSv/h (x10), then mSv/h -> microSv/h (x1000).
                    rate_usv_h = sum(max(float(value), 0.0)
                                     for value in parts[value_start:]) * 10000.0
                except (ValueError, TypeError):
                    continue
                chunk_lat.append(lat); chunk_lon.append(lon)
                chunk_rate.append(rate_usv_h); chunk_time.append(stamp)
                if len(chunk_lat) >= 50000:
                    flush_chunk()
        flush_chunk()
    except OSError as exc:
        return {"error": f"Rate Effective Dose file could not be read: {exc}"}
    if not header_found:
        return {"error": "Rate Effective Dose header was not recognised."}
    if not all_times:
        return {"error": "Rate Effective Dose file contains no readable UTC frames."}
    times = sorted(all_times)
    values = [max(float(frame_max.get(stamp, 0.0)), 0.0) for stamp in times]
    return {"ok": True, "times": times, "values_usv_h": values,
            "aggregation": "maximum DG grid-point effective dose rate inside district"}


def render_multi_district_rate_plot(scenario_id, district_index):
    """Render selected loaded NPP/met/date DG rate series for one district."""
    last = _MULTI_CACHE.get("last") or {}
    scenario = next((row for row in last.get("rate_scenarios", [])
                     if row.get("id") == str(scenario_id)), None)
    if not scenario:
        return {"error": "Selected Rate Effective Dose scenario is unavailable."}
    districts = load_districts() if last.get("country") == "Malaysia" else []
    try:
        di = int(district_index)
    except (TypeError, ValueError):
        return {"error": "Select a valid district."}
    if di < 0 or di >= len(districts):
        return {"error": "Selected district is outside the available district list."}
    path = os.path.realpath(str(scenario.get("path") or ""))
    allowed = os.path.realpath(DISP_OUT)
    try:
        inside = os.path.commonpath([allowed, path]) == allowed
    except ValueError:
        inside = False
    if not inside or not os.path.isfile(path):
        return {"error": "The selected Rate Effective Dose TXT file no longer exists."}
    district = districts[di]
    parsed = read_archived_district_rate_series(path, district)
    if not parsed.get("ok"):
        return parsed

    lower_usv_h = 0.001       # 1 nSv/h
    danger_usv_h = 0.500
    times = parsed["times"]
    values = np.asarray(parsed["values_usv_h"], float)
    shown = np.where(values >= lower_usv_h, values, np.nan)
    peak = float(values.max()) if values.size else 0.0
    above_lower = np.flatnonzero(values >= lower_usv_h)
    above_danger = np.flatnonzero(values >= danger_usv_h)

    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=125)
    ax.plot(times, shown, color="#176b87", linewidth=2.2, marker="o",
            markersize=3.5, label="District maximum effective dose rate")
    ax.axhline(danger_usv_h, color="#c62828", linestyle="--", linewidth=2.0,
               label=r"Public-dose danger reference $\geq$ 0.500 $\mu$Sv h$^{-1}$")
    ax.axhline(lower_usv_h, color="#687782", linestyle=":", linewidth=1.2,
               label=r"Display lower limit = 1 nSv h$^{-1}$")
    ax.set_yscale("log")
    ax.set_ylim(lower_usv_h, max(danger_usv_h * 1.8, peak * 1.35, lower_usv_h * 10.0))
    ax.set_xlabel("Dose-output time (UTC)")
    ax.set_ylabel(r"Effective dose rate ($\mu$Sv h$^{-1}$)")
    ax.set_title(f"District effective-dose-rate time series — {district['name']}, {district['state']}\n"
                 f"{scenario.get('npp', '')} | {scenario.get('met', '')} | "
                 f"accident start {scenario.get('start_utc', '')} UTC",
                 fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    png = _png(fig)

    def stamp_at(indices):
        return times[int(indices[0])].strftime("%Y-%m-%d %H:%M") if len(indices) else None
    return {"ok": True, "png": png, "district": district["name"],
            "state": district["state"], "npp": scenario.get("npp"),
            "met": scenario.get("met"), "start_utc": scenario.get("start_utc"),
            "frames": len(times), "frames_displayed": int(above_lower.size),
            "frames_danger": int(above_danger.size), "peak_usv_h": peak,
            "first_display_utc": stamp_at(above_lower),
            "first_danger_utc": stamp_at(above_danger),
            "lower_limit_usv_h": lower_usv_h,
            "danger_reference_usv_h": danger_usv_h,
            "aggregation": parsed["aggregation"]}


def _focus_receptor_sector(src_lat, src_lon, bbox):
    """Smallest circular bearing sector from a source to a receptor bounding box."""
    if not bbox:
        return None
    south, north, west, east = [float(v) for v in bbox]
    if south <= src_lat <= north and west <= src_lon <= east:
        return {"centre": 0.0, "half_width": 180.0}
    samples = []
    for f in np.linspace(0.0, 1.0, 17):
        samples.extend(((south, west + f * (east - west)),
                        (north, west + f * (east - west)),
                        (south + f * (north - south), west),
                        (south + f * (north - south), east)))
    bearings = sorted({float(RD.bearing_deg(src_lat, src_lon, la, lo)) % 360.0
                       for la, lo in samples})
    if not bearings:
        return None
    gaps = [((bearings[(i + 1) % len(bearings)] - bearings[i]) % 360.0, i)
            for i in range(len(bearings))]
    _, gap_i = max(gaps)
    arc_start = bearings[(gap_i + 1) % len(bearings)]
    arc_width = (bearings[gap_i] - arc_start) % 360.0
    return {"centre": (arc_start + arc_width / 2.0) % 360.0,
            "half_width": arc_width / 2.0}


def _focus_bbox_distance_km(lat, lon, bbox):
    if not bbox:
        return float("inf")
    south, north, west, east = [float(v) for v in bbox]
    near_lat = min(max(float(lat), south), north)
    near_lon = min(max(float(lon), west), east)
    return float(RD.haversine_km(float(lat), float(lon), near_lat, near_lon))


def evaluate_focus_trajectory(rows, src_lat, src_lon, bbox, buffer_km=100.0,
                              angle_buffer_deg=20.0, approach_buffer_km=150.0):
    """Classify exact, near and directionally probable receptor trajectories."""
    if not rows or not bbox:
        return {"ok": False, "error": "No trajectory points or receptor region."}
    ordered = sorted(rows, key=lambda row: abs(float(row.get("age_h", 0.0))))
    distances = [_focus_bbox_distance_km(row["latitude"], row["longitude"], bbox)
                 for row in ordered]
    nearest = min(distances)
    exact = nearest <= 1.0e-6
    near = nearest <= max(float(buffer_km), 0.0)
    first, last = ordered[0], ordered[-1]
    travelled = float(RD.haversine_km(first["latitude"], first["longitude"],
                                     last["latitude"], last["longitude"]))
    bearing_info = TC.endpoint_mean_transport_bearing(ordered)
    bearing = (float(bearing_info["bearing_deg"])
               if travelled >= 10.0 and bearing_info["bearing_deg"] is not None
               else None)
    sector = _focus_receptor_sector(src_lat, src_lon, bbox)
    alignment = (float(RD.ang_diff(bearing, sector["centre"]))
                 if bearing is not None and sector else None)
    start_distance = _focus_bbox_distance_km(src_lat, src_lon, bbox)
    endpoint_distance = _focus_bbox_distance_km(
        last["latitude"], last["longitude"], bbox)
    approaching = nearest <= max(start_distance - 25.0, start_distance * 0.98)
    endpoint_approaching = endpoint_distance <= max(
        start_distance - 25.0, start_distance * 0.98)
    directionally_aligned = bool(
        bearing is not None and sector and
        alignment <= sector["half_width"] + float(angle_buffer_deg))
    directional = bool(directionally_aligned and approaching)
    core_probable = bool(near and directional)
    soft_approach = bool(directionally_aligned and endpoint_approaching and
                         endpoint_distance <= max(float(buffer_km),
                                                  float(approach_buffer_km)))
    probable = bool(core_probable or soft_approach)
    potential = bool(exact or probable)
    reason = ("exact receptor-region entry" if exact else
              f"within {float(buffer_km):.0f} km and aligned toward receptor region"
              if core_probable else
              f"aligned, approaching, and endpoint within {float(approach_buffer_km):.0f} km"
              if soft_approach else
              f"within {float(buffer_km):.0f} km but outside direction sector"
              if near else
              f"directionally aligned but endpoint remains beyond {float(approach_buffer_km):.0f} km"
              if directional else
              "outside receptor distance buffer and direction sector")
    return {"ok": True, "potential": potential, "exact": exact, "near": near,
            "directional": directional, "directionally_aligned": directionally_aligned,
            "probable": probable, "core_probable": core_probable,
            "soft_approach": soft_approach, "reason": reason,
            "nearest_km": round(nearest, 1), "travelled_km": round(travelled, 1),
            "endpoint_receptor_km": round(endpoint_distance, 1),
            "approach_buffer_km": float(approach_buffer_km),
            "bearing_deg": (round(bearing, 1) if bearing is not None else None),
            "bearing_method": "starting point to final-tail points, circular mean",
            "endpoint_points_used": int(bearing_info["n_tail_points"]),
            "endpoint_bearing_resultant": (
                round(float(bearing_info["resultant_length"]), 3)
                if bearing_info["resultant_length"] is not None else None),
            "alignment_deg": (round(alignment, 1) if alignment is not None else None),
            "sector_centre_deg": (round(sector["centre"], 1) if sector else None),
            "sector_half_width_deg": (round(sector["half_width"], 1) if sector else None)}


def check_multi_dispersion_with_trajectories(import_folders, start_stamp,
                                              end_stamp, every_h, country,
                                              buffer_km=100.0,
                                              angle_buffer_deg=20.0):
    """Audit whether every receptor-potential archived TDUMP has a CDUMP."""
    import concurrent.futures
    import datetime as dt

    try:
        start = dt.datetime.strptime(str(start_stamp), "%Y%m%d%H")
        end = dt.datetime.strptime(str(end_stamp), "%Y%m%d%H")
    except ValueError:
        return {"error": "Start/end time must use YYYYMMDDHH."}
    if end < start:
        start, end = end, start
    interval = max(1, int(every_h))
    n_slots = int((end - start).total_seconds() // 3600 // interval) + 1
    planned = [start + dt.timedelta(hours=interval * i) for i in range(n_slots)]
    bbox = COUNTRY_BBOX.get(country)
    if not bbox:
        return {"error": f"Receptor-region geometry is unavailable for {country}."}

    dispersion_base = os.path.realpath(os.path.join(DISP_OUT, "Multi_Dispersion_TXT"))
    trajectory_base = os.path.realpath(os.path.join(CLUSTER_OUT, "Trajectory_TXT"))
    selected = []
    def infer_legacy_met(trajectory_dir, planned_dates):
        candidates = [os.path.join(trajectory_dir, launch.strftime("%Y%m%d_%H") + ".txt")
                      for launch in planned_dates]
        sample = next((path for path in candidates if os.path.isfile(path)), None)
        if sample is None and os.path.isdir(trajectory_dir):
            sample = next((item.path for item in os.scandir(trajectory_dir)
                           if item.is_file() and item.name.lower().endswith(".txt")), None)
        if not sample:
            return None, []
        try:
            with open(sample, "rb") as fh:
                lines = [line.decode("utf-8", "ignore").strip() for line in fh.readlines()[:12]
                         if line.strip()]
            ngrid = int(lines[0].split()[0])
            grid_ids = [lines[i].split()[0].upper() for i in range(1, min(ngrid + 1, len(lines)))]
            inferred = ("ERA5" if any(token.startswith(("ECM", "ERA")) for token in grid_ids)
                        else "GDAS" if any(token.startswith(("GDA", "GFS")) for token in grid_ids)
                        else "NCEP" if any(token.startswith(("NCE", "R2", "REAN")) for token in grid_ids)
                        else None)
            return inferred, grid_ids
        except Exception:
            return None, []

    for raw_folder in list(import_folders or []):
        raw = str(raw_folder).strip().replace("\\", "/")
        parts = [part for part in raw.split("/") if part]
        valid = (len(parts) in (1, 2) and all(
            part not in (".", "..") and os.path.basename(part) == part for part in parts))
        dispersion_root = (os.path.realpath(os.path.join(dispersion_base, *parts))
                           if valid else "")
        try:
            inside = (valid and os.path.commonpath([dispersion_base, dispersion_root]) ==
                      dispersion_base)
        except ValueError:
            inside = False
        if not inside or not os.path.isdir(os.path.join(dispersion_root, "CDUMP")):
            return {"error": f"Invalid dispersion archive: {raw_folder}"}
        npp = parts[0]; met = parts[1] if len(parts) == 2 else "Legacy"
        exact_traj = os.path.realpath(os.path.join(trajectory_base, *parts, "TDUMP"))
        legacy_traj = os.path.realpath(os.path.join(trajectory_base, npp, "TDUMP"))
        if os.path.isdir(exact_traj):
            trajectory_dir = exact_traj; met_verified = len(parts) == 2
            inferred_met = met if len(parts) == 2 else None
            grid_ids = []
        elif os.path.isdir(legacy_traj):
            trajectory_dir = legacy_traj
            inferred_met, grid_ids = infer_legacy_met(trajectory_dir, planned)
            met_verified = (met == "Legacy" or
                            bool(inferred_met and inferred_met.upper() == met.upper()))
        else:
            trajectory_dir = exact_traj; met_verified = False
            inferred_met = None; grid_ids = []
        selected.append({"folder": raw, "npp": npp, "met": met,
                         "dispersion_dir": os.path.join(dispersion_root, "CDUMP"),
                         "trajectory_dir": trajectory_dir,
                         "met_verified": bool(met_verified),
                         "trajectory_met": inferred_met,
                         "trajectory_grid_ids": grid_ids})
    if not selected:
        return {"error": "Select at least one archived NPP/met dispersion folder."}

    def inspect_slot(archive, launch):
        basename = launch.strftime("%Y%m%d_%H") + ".txt"
        trajectory_path = os.path.join(archive["trajectory_dir"], basename)
        dispersion_path = os.path.join(archive["dispersion_dir"], basename)
        result = {"start_utc": launch.strftime("%Y-%m-%d %H:%M"),
                  "file": basename, "trajectory_exists": False,
                  "trajectory_valid": False, "status": "TRAJECTORY MISSING",
                  "potential": False,
                  "cdump_exists": bool(os.path.isfile(dispersion_path) and
                                       os.path.getsize(dispersion_path) > 0)}
        if not os.path.isfile(trajectory_path):
            return result
        result["trajectory_exists"] = True
        try:
            clean = TRAJ.clean_tdump(TRAJ.parse_tdump(trajectory_path))
            groups = {}
            for row in clean:
                groups.setdefault(row.get("trajectory", 1), []).append(row)
            assessments = []
            for rows in groups.values():
                ordered = sorted(rows, key=lambda row: abs(float(row.get("age_h", 0.0))))
                if not ordered:
                    continue
                assessments.append(evaluate_focus_trajectory(
                    ordered, ordered[0]["latitude"], ordered[0]["longitude"], bbox,
                    buffer_km=buffer_km, angle_buffer_deg=angle_buffer_deg))
            assessments = [row for row in assessments if row.get("ok")]
            if not assessments:
                result["status"] = "TRAJECTORY INVALID"
                return result
            result["trajectory_valid"] = True
            potential = [row for row in assessments if row.get("potential")]
            result["potential"] = bool(potential)
            result["status"] = ("REACH" if any(row.get("exact") for row in potential)
                                else "PROBABLE" if potential else "NOT REACH")
            nearest = min((row.get("nearest_km") for row in assessments
                           if row.get("nearest_km") is not None), default=None)
            result["nearest_km"] = nearest
            if potential:
                reasons = sorted({str(row.get("reason")) for row in potential
                                  if row.get("reason")})
                result["reason"] = "; ".join(reasons)
        except Exception as exc:
            result["status"] = "TRAJECTORY ERROR"
            result["error"] = str(exc)
        return result

    rows = []
    total_jobs = len(selected) * len(planned)
    workers = min(8, max(1, os.cpu_count() or 1), max(1, total_jobs))
    for archive in selected:
        details = []
        if os.path.isdir(archive["trajectory_dir"]):
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                details = list(pool.map(lambda launch: inspect_slot(archive, launch), planned))
        else:
            details = [inspect_slot(archive, launch) for launch in planned]
        potential = [row for row in details if row.get("potential")]
        covered = [row for row in potential if row.get("cdump_exists")]
        missing = [row for row in potential if not row.get("cdump_exists")]
        row = {"folder": archive["folder"], "npp": archive["npp"],
               "met": archive["met"], "met_verified": archive["met_verified"],
               "trajectory_met": archive.get("trajectory_met"),
               "trajectory_grid_ids": archive.get("trajectory_grid_ids", []),
               "trajectory_folder_exists": os.path.isdir(archive["trajectory_dir"]),
               "trajectory_folder": os.path.relpath(archive["trajectory_dir"], BASE_DIR),
               "scheduled_slots": len(planned),
               "trajectory_files": sum(item["trajectory_exists"] for item in details),
               "trajectory_valid": sum(item["trajectory_valid"] for item in details),
               "trajectory_missing": sum(not item["trajectory_exists"] for item in details),
               "trajectory_errors": sum(item["status"] in
                    ("TRAJECTORY ERROR", "TRAJECTORY INVALID") for item in details),
               "potential_dates": len(potential), "cdump_available": len(covered),
               "cdump_missing": len(missing),
               "coverage_pct": round(100.0 * len(covered) / len(potential), 1)
                               if potential else 100.0,
               "complete": bool(not missing and archive["met_verified"] and
                                os.path.isdir(archive["trajectory_dir"]) and
                                not any(not item["trajectory_exists"] for item in details) and
                                not any(item["status"] in
                                    ("TRAJECTORY ERROR", "TRAJECTORY INVALID")
                                    for item in details)),
               "missing_dates": [{key: item.get(key) for key in
                    ("start_utc", "status", "reason", "nearest_km", "file")}
                    for item in missing],
               "trajectory_missing_dates": [item["start_utc"] for item in details
                                             if not item["trajectory_exists"]],
               "trajectory_error_dates": [{"start_utc": item["start_utc"],
                                             "status": item["status"],
                                             "error": item.get("error")}
                                            for item in details if item["status"] in
                                            ("TRAJECTORY ERROR", "TRAJECTORY INVALID")]}
        rows.append(row)

    potential_total = sum(row["potential_dates"] for row in rows)
    available_total = sum(row["cdump_available"] for row in rows)
    missing_total = sum(row["cdump_missing"] for row in rows)
    trajectory_missing_total = sum(row["trajectory_missing"] for row in rows)
    trajectory_error_total = sum(row["trajectory_errors"] for row in rows)
    complete = bool(all(row["complete"] for row in rows))
    return {"ok": True, "country": country, "start_utc": start.strftime("%Y-%m-%d %H:%M"),
            "end_utc": end.strftime("%Y-%m-%d %H:%M"), "interval_h": interval,
            "scheduled_dates": len(planned), "folders": len(rows), "rows": rows,
            "potential_total": potential_total, "cdump_available": available_total,
            "cdump_missing": missing_total,
            "trajectory_missing": trajectory_missing_total,
            "trajectory_errors": trajectory_error_total,
            "coverage_pct": round(100.0 * available_total / potential_total, 1)
                            if potential_total else 100.0,
            "complete": complete, "buffer_km": float(buffer_km),
            "approach_buffer_km": 150.0,
            "angle_buffer_deg": float(angle_buffer_deg)}


def check_cluster_relevant_dispersion(met_source=None):
    """Match cached receptor-relevant trajectory dates to one NPP/met CDUMP folder."""
    last = _CLUSTER_CACHE.get("last") or {}
    cached = _CLUSTER_CACHE.get("relevancy") or {}
    rel = cached.get("rel") or {}
    if not last.get("rows_by_traj") or not rel.get("per"):
        return {"error": "Compute Receptor-region direction relevancy first."}
    location = str(last.get("location") or "").strip()
    met = str(met_source or last.get("met_source") or "").strip().upper()
    if (not location or os.path.basename(location) != location or
            met not in {"ERA5", "GDAS", "NCEP"}):
        return {"error": "Valid cached NPP location and meteorological dataset are required."}
    cdump_dir = os.path.realpath(os.path.join(
        DISP_OUT, "Multi_Dispersion_TXT", location, met, "CDUMP"))
    base = os.path.realpath(os.path.join(DISP_OUT, "Multi_Dispersion_TXT"))
    try:
        if os.path.commonpath([base, cdump_dir]) != base:
            return {"error": "Resolved CDUMP folder is outside the dispersion archive."}
    except ValueError:
        return {"error": "Invalid CDUMP folder."}
    relevant = sorted({str(row.get("start")) for row in rel.get("per", [])
                       if row.get("relevant") and row.get("start")})
    dates = []
    for label in relevant:
        try:
            launch = datetime.datetime.strptime(label, "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        filename = launch.strftime("%Y%m%d_%H") + ".txt"
        path = os.path.join(cdump_dir, filename)
        exists = bool(os.path.isfile(path) and os.path.getsize(path) > 0)
        dates.append({"start_utc": label, "stamp": launch.strftime("%Y%m%d%H"),
                      "file": filename, "exists": exists})
    missing = [row for row in dates if not row["exists"]]
    result = {"ok": True, "location": location, "met": met,
              "country": cached.get("country"),
              "folder": os.path.relpath(cdump_dir, BASE_DIR),
              "folder_exists": os.path.isdir(cdump_dir),
              "n_relevant": len(dates),
              "n_available": len(dates) - len(missing), "n_missing": len(missing),
              "complete": not missing, "dates": dates, "missing_dates": missing,
              "trajectory_setup": last.get("trajectory_setup") or {}}
    _CLUSTER_CACHE["dispersion_check"] = result
    return result


def run_cluster_missing_relevant_dispersion(met_source, selected_stamps, settings,
                                            progress_id=None):
    """Generate only selected missing relevant dates using Multi-Dispersion settings."""
    audit = check_cluster_relevant_dispersion(met_source)
    if not audit.get("ok"):
        return audit
    missing = {row["stamp"] for row in audit.get("missing_dates", [])}
    requested = sorted({str(stamp) for stamp in (selected_stamps or []) if str(stamp) in missing})
    if not requested:
        return {"error": "Select at least one currently missing relevant date."}
    last = _CLUSTER_CACHE.get("last") or {}
    src = last.get("src")
    if not src:
        return {"error": "Trajectory source coordinates are unavailable."}
    try:
        nuclides = settings.get("nuclides") or None
        result = run_multi_dispersion(
            float(src[0]), float(src[1]), audit["location"], audit.get("country") or "Malaysia",
            requested[0], requested[-1],
            int((last.get("trajectory_setup") or {}).get("every_h", 24)),
            max(1, int(settings.get("run_hours", 120))), audit["met"], nuclides,
            grid_res=float(settings.get("grid_res", 0.25)),
            grid_span=float(settings.get("grid_span", 60.0)),
            out_every=max(1, int(settings.get("out_every", 6))),
            numpar=max(1, int(settings.get("numpar", 2500))),
            maxpar=max(1, int(settings.get("maxpar", 500000))),
            max_runs=max(len(requested), int(settings.get("max_runs", len(requested)))),
            j_target=float(settings.get("j_target", 0.80)),
            max_new_erms=max(1, int(settings.get("max_new_erms", 20))),
            erms_strategy=str(settings.get("erms_strategy") or "existing_add"),
            erms_include_j3=bool(settings.get("include_j3", True)),
            erms_weight_sets=settings.get("erms_weights") or None,
            archive_txt=True, import_data=False, focus_traj=False,
            progress_id=progress_id, selected_start_stamps=requested)
    except (TypeError, ValueError) as exc:
        return {"error": f"Invalid Multi-Dispersion settings: {exc}"}
    refreshed = check_cluster_relevant_dispersion(audit["met"])
    return {"ok": bool(result.get("ok")), "requested": requested,
            "n_requested": len(requested), "run_error": result.get("error"),
            "n_runs": result.get("n_runs", 0), "errors": result.get("errors", 0),
            "check": refreshed}


def run_focus_trajectory(src_lat, src_lon, launch, run_hours, source, bbox,
                         buffer_km=100.0, angle_buffer_deg=20.0):
    """Run one lightweight forward HYSPLIT trajectory for Focus Traj screening."""
    import datetime as dt
    duration = max(abs(int(run_hours)), 1)
    end = launch + dt.timedelta(hours=duration)
    met_files = met_files_for(source, launch, end)
    missing = [os.path.join(folder, filename) for folder, filename in met_files
               if not os.path.isfile(os.path.join(folder, filename))]
    if missing:
        return {"ok": False, "error": "Missing trajectory meteorology: " + ", ".join(missing)}
    outfile = f"tdump_focus_{launch:%Y%m%d%H}"
    outpath = os.path.join(HYSPLIT_WORKING, outfile)
    try:
        if os.path.isfile(outpath):
            os.remove(outpath)
        template = TRAJ.read_control_template(traj_template_path())
        control, _ = TRAJ.build_control(
            launch.year, launch.month, launch.day, launch.hour,
            [(float(src_lat), float(src_lon), 10.0)], duration, template,
            outfile=outfile, met_files=met_files)
        with open(HYSPLIT_CONTROL, "w", encoding="utf-8") as fh:
            fh.write(control)
        if os.path.isfile(SETUP_CFG):
            os.remove(SETUP_CFG)
        ok, log = TRAJ.run_hysplit(HYSPLIT_WORKING, HYSPLIT_EXE,
                                   output_file=outfile)
        if not ok or not os.path.isfile(outpath):
            return {"ok": False, "error": (log or "Trajectory output was not produced.")[-1000:]}
        rows = TRAJ.clean_tdump(TRAJ.parse_tdump(outpath))
        result = evaluate_focus_trajectory(rows, src_lat, src_lon, bbox,
                                           buffer_km, angle_buffer_deg)
        result["n_points"] = len(rows)
        return result
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            if os.path.isfile(outpath):
                os.remove(outpath)
        except OSError:
            pass


def run_multi_dispersion(src_lat, src_lon, name, country, start_stamp, end_stamp,
                         every_h, run_hours, source="ERA5", nuclides=None,
                         grid_res=0.25, grid_span=60.0, out_every=6,
                         numpar=2500, maxpar=500000, max_runs=200, thr_frac=1e-3,
                         j_target=0.80, max_new_erms=20, relate_weather=False,
                         erms_strategy="existing_add", erms_include_j3=True,
                         erms_weight_sets=None,
                         archive_txt=False, import_data=False, import_folder=None,
                         import_folders=None, focus_traj=False, focus_buffer_km=100.0,
                         progress_id=None, selected_start_stamps=None,
                         min_import_file_kb=10000.0,
                         stored_erms_layout_id=None,
                         risk_weight_frequency=0.40,
                         risk_weight_dose=0.30,
                         risk_weight_population=0.30):
    """Iterative dispersion ensemble (no clustering). For EACH start time it runs
    hycs_std, converts cdump to temporary ASCII; after ALL runs, every file is combined to compute how
    OFTEN the plume reaches the receptor (reach frequency), a frequency map, the most
    frequently affected districts, and a reach timeline. Windows-only; best-effort."""
    import datetime as dt, shutil, time
    _multi_started = time.perf_counter()
    _stage_started = _multi_started
    _stage_seconds = {}

    def _mark_stage(name):
        """Record wall time of the just-completed phase."""
        nonlocal _stage_started
        now = time.perf_counter()
        _stage_seconds[name] = round(now - _stage_started, 3)
        _stage_started = now

    def progress(stage, message, stamp=None, status="info", current=None,
                 total=None, done=False):
        update_multi_progress(progress_id, stage, message, stamp=stamp,
                              status=status, current=current, total=total, done=done)

    progress("setup", "Validating dates, receptor and simulation settings.")
    stored_erms_layout = None
    if stored_erms_layout_id:
        if not import_data:
            return {"error": "Stored ERMS reuse is available only with Import Data enabled."}
        stored_erms_layout = load_stored_erms_layout(stored_erms_layout_id)
        if not stored_erms_layout:
            return {"error": "The selected stored ERMS layout is missing or invalid."}
        progress("setup", f"Loaded stored ERMS layout: {stored_erms_layout.get('name')} "
                 f"({len(stored_erms_layout.get('stations') or [])} station(s)); "
                 "detector-location optimization will be skipped.")
    try:
        min_import_file_kb = max(float(min_import_file_kb), 0.0)
    except (TypeError, ValueError):
        min_import_file_kb = 10000.0
    min_import_file_bytes = int(round(min_import_file_kb * 1024.0))
    reach_setting = dispersion_reach_setting()
    activity_min = float(reach_setting["activity_min"])
    had_previous_dispersion = "last" in _DISP_CACHE
    previous_dispersion = _DISP_CACHE.get("last")
    tgt = CAPITALS.get(country, MALAYSIA_TARGET); bbox = COUNTRY_BBOX.get(country)
    try:
        sdt = dt.datetime.strptime(str(start_stamp), "%Y%m%d%H")
        edt = dt.datetime.strptime(str(end_stamp), "%Y%m%d%H")
    except ValueError:
        progress("error", "Start/end time is invalid; expected YYYYMMDDHH.",
                 status="error", done=True)
        return {"error": "Start/end time must be YYYYMMDDHH."}
    every_h = max(1, int(every_h))
    explicit_starts = []
    for raw_stamp in list(selected_start_stamps or []):
        try:
            explicit_starts.append(dt.datetime.strptime(str(raw_stamp), "%Y%m%d%H"))
        except ValueError:
            return {"error": f"Invalid selected dispersion timestamp: {raw_stamp}"}
    explicit_starts = sorted(set(explicit_starts))
    if explicit_starts:
        sdt, edt = explicit_starts[0], explicit_starts[-1]
        planned_starts = explicit_starts
    else:
        if edt < sdt:
            sdt, edt = edt, sdt
        planned_starts = [sdt + dt.timedelta(hours=every_h * i)
                          for i in range(int((edt - sdt).total_seconds() // 3600 // every_h) + 1)]
    n_steps = len(planned_starts)
    if n_steps > max_runs and not import_data:
        progress("error", f"Planned runs exceed the limit ({n_steps} > {max_runs}).",
                 status="error", done=True)
        return {"error": f"Too many runs ({n_steps} > {max_runs}). Increase the interval "
                "or shorten the window."}
    if import_data and n_steps > 100000:
        return {"error": "Import schedule exceeds the safety limit of 100,000 dates."}
    progress("setup", f"Prepared {n_steps} starting date(s), every {every_h} h.",
             current=0, total=n_steps)
    nuclides = nuclides or [{"name": "Cs-137", "rate": 1.0, "hours": ""},
                            {"name": "I-131", "rate": 1.0, "hours": ""}]
    if not import_data:
        try:
            write_activity_unit(nuclides)
        except Exception:
            pass
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name))
    import_root = None
    import_roots = []
    reuse_archives = []
    if import_data:
        progress("archives", "Validating selected archived-dispersion folders.")
        base = os.path.realpath(os.path.join(DISP_OUT, "Multi_Dispersion_TXT"))
        requested = list(import_folders or [])
        if import_folder and import_folder not in requested:
            requested.insert(0, import_folder)
        requested = [str(value).strip() for value in requested if str(value).strip()]
        invalid = []
        for requested_folder in requested:
            raw = requested_folder.replace("\\", "/")
            parts = [part for part in raw.split("/") if part]
            valid = (len(parts) in (1, 2) and
                     all(part not in (".", "..") and os.path.basename(part) == part
                         for part in parts))
            root = os.path.realpath(os.path.join(base, *parts)) if valid else ""
            cdump_dir = os.path.realpath(os.path.join(root, "CDUMP")) if root else ""
            try:
                inside = os.path.commonpath([base, cdump_dir]) == base
            except ValueError:
                inside = False
            if not valid or not inside or not os.path.isdir(cdump_dir):
                invalid.append(requested_folder)
                continue
            if root not in import_roots:
                import_roots.append(root)
                reuse_archives.append({"root": root, "cdump": cdump_dir,
                                       "cumulative": os.path.join(root, "Cumulative Dose"),
                                       "rate": os.path.join(root, "Rate Effective Dose"),
                                       "npp": parts[0],
                                       "met": parts[1] if len(parts) == 2 else "Legacy"})
            if len(parts) == 2 and len(import_roots) == 1:
                source = parts[1]
        if not reuse_archives:
            progress("error", "No valid dispersion archive was found.",
                     status="error", done=True)
            return {"error": "No valid selected dispersion archive was found under "
                    "dispersion_output/Multi_Dispersion_TXT."}
        if invalid:
            progress("error", "Invalid archive selection: " + ", ".join(invalid),
                     status="error", done=True)
            return {"error": "Invalid dispersion archive selection: " + ", ".join(invalid)}
        import_root = import_roots[0]
        # Imported files are authoritative; never copy them back over themselves.
        archive_txt = False
    cdump_txt = os.path.join(HYSPLIT_WORKING, "cdump.txt")
    safe_met = "".join(c if (c.isalnum() or c in "-_") else "_"
                       for c in str(source or "ERA5"))
    default_archive_root = os.path.join(
        DISP_OUT, "Multi_Dispersion_TXT", safe, safe_met)
    if not import_data:
        default_cdump_dir = os.path.join(default_archive_root, "CDUMP")
        if os.path.isdir(default_cdump_dir):
            reuse_archives.append({"root": default_archive_root,
                                   "cdump": default_cdump_dir,
                                   "cumulative": os.path.join(default_archive_root,
                                                               "Cumulative Dose"),
                                   "rate": os.path.join(default_archive_root,
                                                        "Rate Effective Dose"),
                                   "npp": str(name), "met": str(source)})
    archive_root = None
    archive_dirs = {}
    archive_files = {"cdump": 0, "cumulative_dose": 0, "rate_dose": 0}
    archive_errors = []
    def _path_key(path):
        # Archive roots were already realpath-validated above.  abspath+normcase
        # is sufficient for dictionary identity and avoids a slow Windows
        # filesystem resolution call for every scenario and lookup.
        return os.path.normcase(os.path.abspath(path)) if path else ""
    if archive_txt:
        archive_root = default_archive_root
        archive_dirs = {
            "cdump": os.path.join(archive_root, "CDUMP"),
            "cumulative_dose": os.path.join(archive_root, "Cumulative Dose"),
            "rate_dose": os.path.join(archive_root, "Rate Effective Dose"),
        }
        for folder in archive_dirs.values():
            os.makedirs(folder, exist_ok=True)
    # Frequency denominator is the complete schedule, never only the files that
    # happened to run successfully. With imported multi-folder data, every
    # selected NPP/met folder contributes one scheduled scenario per start slot.
    expected_archive_slots = (n_steps * len(reuse_archives) if import_data else n_steps)
    fast_import_mode = bool(import_data and expected_archive_slots >= 500)
    wanted_archive_names = {f"{launch:%Y%m%d}_{launch.hour:02d}.txt"
                            for launch in planned_starts}
    filtered_small_cdump_files = []
    # Lightweight manifest used by the whole import flow. No CDUMP/dose file
    # content is opened until its CDUMP name and size have passed this gate.
    accepted_matches_by_name = {}
    filtered_counts_by_name = {}
    accepted_names_by_npp = {}
    if import_data:
        progress("archives", f"Indexing archives with minimum CDUMP size "
                 f"{min_import_file_kb:,.0f} kB; accepted dates are shared with "
                 "cumulative and rate dose folders.")
        for archive in reuse_archives:
            accepted_cdump = {}
            rejected_names = set()
            for item in os.scandir(archive["cdump"]):
                if not item.is_file() or item.name not in wanted_archive_names:
                    continue
                try:
                    size_bytes = int(item.stat().st_size)
                except OSError:
                    size_bytes = 0
                if size_bytes >= min_import_file_bytes:
                    accepted_cdump[item.name] = item.path
                else:
                    rejected_names.add(item.name)
                    filtered_small_cdump_files.append({
                        "npp": str(archive.get("npp") or name),
                        "met": str(archive.get("met") or source),
                        "file": item.name, "size_kb": round(size_bytes / 1024.0, 1)})
            archive["cdump_index"] = accepted_cdump
            archive["filtered_small_names"] = rejected_names
            for accepted_name, accepted_path in accepted_cdump.items():
                accepted_matches_by_name.setdefault(accepted_name, []).append(
                    (archive, accepted_path))
            for rejected_name in rejected_names:
                filtered_counts_by_name[rejected_name] = (
                    filtered_counts_by_name.get(rejected_name, 0) + 1)
            accepted_names_by_npp.setdefault(
                str(archive.get("npp") or name), set()).update(accepted_cdump)
            # This is the authoritative cross-folder date filter. A cumulative
            # or rate file is never loaded when its same-date CDUMP was rejected.
            accepted_names = set(accepted_cdump)
            cumulative_dir = archive.get("cumulative")
            archive["cumulative_index"] = {}
            if cumulative_dir and os.path.isdir(cumulative_dir):
                for accepted_name in accepted_names:
                    accepted_path = os.path.join(cumulative_dir, accepted_name)
                    if os.path.isfile(accepted_path):
                        archive["cumulative_index"][accepted_name] = accepted_path
            rate_dir = archive.get("rate")
            archive["rate_index"] = {}
            if rate_dir and os.path.isdir(rate_dir):
                for accepted_name in accepted_names:
                    accepted_path = os.path.join(rate_dir, accepted_name)
                    if os.path.isfile(accepted_path):
                        archive["rate_index"][accepted_name] = accepted_path
        progress("archives", f"File-size manifest complete: "
                 f"{sum(len(items) for items in accepted_matches_by_name.values()):,} "
                 f"CDUMP file(s) accepted and {len(filtered_small_cdump_files):,} rejected. "
                 "Only accepted dates will now be loaded.", status="complete")
    performance_info = {
        "fast_import_mode": fast_import_mode,
        "parser": "NumPy vectorised one-pass summary",
        "indexed_cdump_files": sum(len(a.get("cdump_index") or {}) for a in reuse_archives),
        "indexed_dose_files": sum(len(a.get("cumulative_index") or {}) for a in reuse_archives),
        "indexed_rate_files": sum(len(a.get("rate_index") or {}) for a in reuse_archives),
        "min_import_file_kb": min_import_file_kb,
        "filtered_small_cdump_files": len(filtered_small_cdump_files),
        "weather_predictor_mode": ("launch-time batch" if fast_import_mode
                                   else "period-window detailed"),
        "workers": 1,
    }
    expected_slots_by_npp = {}
    if import_data:
        for archive in reuse_archives:
            npp_name = str(archive.get("npp") or name)
            expected_slots_by_npp[npp_name] = expected_slots_by_npp.get(npp_name, 0) + n_steps
    else:
        expected_slots_by_npp[str(name)] = n_steps

    # Stop before loading district boundaries, weather, cumulative dose or rate
    # dose when the cheap manifest has no qualifying CDUMP at all.
    if import_data and not accepted_matches_by_name:
        message = (f"No imported CDUMP passed the minimum file-size filter of "
                   f"{min_import_file_kb:,.0f} kB; "
                   f"{len(filtered_small_cdump_files)} small file(s) were excluded.")
        progress("complete", message, status="warning", done=True)
        return {"error": message, "n_planned": n_steps,
                "frequency_denominator": expected_archive_slots,
                "performance": performance_info,
                "import_data": {"enabled": True,
                                "min_file_size_kb": min_import_file_kb,
                                "matched": 0,
                                "missing": expected_archive_slots,
                                "filtered_small_files": len(filtered_small_cdump_files),
                                "filtered_examples": filtered_small_cdump_files[:20]}}

    progress("districts", f"Loading receptor and district boundaries for {country}.")
    D = load_districts() if country == "Malaysia" else []
    multi_tmp = os.path.join(DISP_OUT, "_multi_tmp")
    os.makedirs(multi_tmp, exist_ok=True)
    progress("cleanup", "Clearing stale temporary multi-dispersion files.")
    for old in os.listdir(multi_tmp):
        old_path = os.path.join(multi_tmp, old)
        if os.path.isfile(old_path):
            try:
                os.remove(old_path)
            except OSError:
                pass

    _mark_stage("setup_and_archive_index")
    # per-run source weather (ERA5 2D) for the weather<->dispersion correlation
    progress("weather", "Preparing launch-time weather predictors.")
    def _npp_key(value):
        return "".join(char.lower() for char in str(value or "") if char.isalnum())

    source_points = {_npp_key(name): {"name": str(name),
                                      "lat": float(src_lat), "lon": float(src_lon)}}
    if import_data:
        station_lookup = {_npp_key(station.get("name")): station
                          for station in load_stations() if station.get("name")}
        for archive in reuse_archives:
            npp_name = str(archive.get("npp") or name)
            key = _npp_key(npp_name)
            station = station_lookup.get(key)
            if station:
                source_points[key] = {"name": npp_name,
                                      "lat": float(station["lat"]),
                                      "lon": float(station["lon"])}
            elif key not in source_points:
                archive_errors.append(
                    f"Weather correlation skipped for {npp_name}: NPP coordinates not found.")
    for point in source_points.values():
        point["bearing_to_receptor"] = RD.bearing_deg(
            point["lat"], point["lon"], tgt[0], tgt[1])
    exact_weather_by_npp = {}
    if import_data and not relate_weather:
        exact_source_weather = {}
        performance_info["weather_predictor_mode"] = "skipped (Relate with weather off)"
    else:
        planned_by_file = {f"{launch:%Y%m%d}_{launch.hour:02d}.txt": launch
                           for launch in planned_starts}
        for key, point in source_points.items():
            weather_starts = planned_starts
            if import_data:
                accepted_for_source = accepted_names_by_npp.get(point["name"], set())
                weather_starts = [planned_by_file[file_name]
                                  for file_name in accepted_for_source
                                  if file_name in planned_by_file]
                weather_starts.sort()
                if not weather_starts:
                    exact_weather_by_npp[key] = {}
                    continue
            try:
                exact_weather_by_npp[key] = source_weather_at_times(
                    weather_starts, point["lat"], point["lon"], include_stability=True)
            except Exception as exc:
                exact_weather_by_npp[key] = {}
                archive_errors.append(
                    f"Weather predictors unavailable for {point['name']}: {exc}")
        exact_source_weather = exact_weather_by_npp.get(_npp_key(name), {})
        performance_info["weather_predictor_sources"] = len(
            [values for values in exact_weather_by_npp.values() if values])

    def _src_predictors(t0, npp_name=None):
        if import_data and not relate_weather:
            return None
        key = _npp_key(npp_name or name)
        point = source_points.get(key)
        if not point:
            return None
        exact_for_source = exact_weather_by_npp.get(key, exact_source_weather)
        if import_data or fast_import_mode:
            exact = exact_for_source.get(t0) or {}
            if not exact:
                return None
            return {"speed": exact.get("speed"),
                    "align": (RD.ang_diff(exact.get("to_dir"), point["bearing_to_receptor"])
                              if exact.get("to_dir") is not None else None),
                    "dir_std": None, "blh": exact.get("blh"),
                    "precip": exact.get("precip"),
                    "stability_ri": exact.get("stability_ri")}
        t1 = t0 + dt.timedelta(hours=int(run_hours))
        mset = []; cur = dt.date(t0.year, t0.month, 1); last = dt.date(t1.year, t1.month, 1)
        while cur <= last:
            mset.append((MONTHS[cur.month - 1], cur.year))
            cur = dt.date(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1)
        si = int(t0.strftime("%Y%m%d")); ei = int(t1.strftime("%Y%m%d"))
        try:
            with _LOCK:
                env = sample_source_env(mset, si, ei, src_lat, src_lon)
        except Exception:
            env = None
        if not env:
            return None
        exact = exact_for_source.get(t0, {})
        return {"speed": env["speed"],
                "align": RD.ang_diff(env["to_dir"], point["bearing_to_receptor"]),
                "dir_std": env["dir_std"], "blh": env["mean_blh"],
                "precip": env["total_precip"],
                "stability_ri": exact.get("stability_ri")}

    _mark_stage("weather_predictors")
    # ---- phase 1: run each simulation, save cdump_<location>_<date>.txt ----
    saved = []            # (stamp, path, fname, status)
    protected_archive_paths = set()
    dist_dose_max = {}    # di -> max cumulative effective dose (mSv) across runs
    run_dose = {}         # stamp -> global and selected-country cumulative DG maxima
    dose_runs = 0; dose_errors = 0
    run_pred = {}         # (stamp, normalised NPP) -> source-weather predictors
    focus_records = []
    focus_rejected = set()
    focus_trajectory_errors = set()
    reused_dates = set()
    generated_dates = set()
    path_source = {}       # real CDUMP path -> {npp, met}
    dose_by_path = {}      # real CDUMP path -> cumulative DG district grid summary
    dose_scenarios = []    # lightweight selectable map references; grids stay on disk
    rate_scenarios = []    # on-demand DG district time-series references; data stay on disk
    rate_scenario_paths = set()
    dist_dose_sum = {}     # district cumulative dose summed across dose-enabled scenarios
    dist_dose_sumsq = {}   # squared sum; missing district/scenario dose is zero
    dist_dose_date = {}    # district -> {value, start_utc, npp}
    dist_npp_passage = {}  # district -> NPP -> thresholded passage count
    dist_npp_dose_max = {} # district -> NPP -> maximum cumulative dose
    dose_scenario_count = 0
    dose_requests = []
    district_point_cache = {}
    if D:
        district_bbox = (min(d["bbox"][1] for d in D),
                         max(d["bbox"][3] for d in D),
                         min(d["bbox"][0] for d in D),
                         max(d["bbox"][2] for d in D))
    else:
        district_bbox = None

    def _assign_district_points(lats_in, lons_in):
        """Assign only Malaysian points and reuse coordinate results across files."""
        la = np.asarray(lats_in, float); lo = np.asarray(lons_in, float)
        result = np.full(la.size, -1, dtype=np.int32)
        if not D or la.size == 0:
            return result
        y0, y1, x0, x1 = district_bbox
        inside = np.flatnonzero((la >= y0) & (la <= y1) & (lo >= x0) & (lo <= x1))
        if inside.size == 0:
            return result
        keys = [(round(float(la[i]), 5), round(float(lo[i]), 5)) for i in inside]
        missing = []
        seen_missing = set()
        for key in keys:
            if key not in district_point_cache and key not in seen_missing:
                seen_missing.add(key); missing.append(key)
        if missing:
            assign_fast = getattr(DIST, "assign_points_fast", DIST.assign_points)
            assigned = assign_fast([key[0] for key in missing],
                                   [key[1] for key in missing], D)
            district_point_cache.update({key: int(di) for key, di in zip(missing, assigned)})
        result[inside] = np.asarray([district_point_cache.get(key, -1) for key in keys],
                                    dtype=np.int32)
        return result
    npp_contribution_raw = {}
    for archive in (reuse_archives if import_data else [{"npp": str(name), "met": str(source)}]):
        npp_name = str(archive.get("npp") or name)
        raw = npp_contribution_raw.setdefault(npp_name, {
            "npp": npp_name, "met": set(), "runs": 0, "events_reached": 0,
            "timeline": [], "districts": set(), "dose_observations": []})
        raw["met"].add(str(archive.get("met") or source))
    focus_file = None
    if focus_traj:
        try:
            focus_dir = os.path.join(default_archive_root, "Focus_Traj")
            os.makedirs(focus_dir, exist_ok=True)
            focus_file = os.path.join(
                focus_dir,
                f"Focus_Traj_{sdt:%Y%m%d%H}_{edt:%Y%m%d%H}_{every_h}h.txt")
            with open(focus_file, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# Focus Traj receptor screening — written before dispersion\n")
                fh.write(f"# NPP: {name}\n# Receptor: {country}\n")
                fh.write(f"# Distance buffer (km): {float(focus_buffer_km):.1f}\n")
                fh.write("# Direction-sector buffer (degree): 20.0\n")
                fh.write("START_UTC\tSTATUS\tPOTENTIAL\tREASON\tNEAREST_KM\t"
                         "BEARING_DEG\tALIGNMENT_DEG\n")
        except Exception as exc:
            archive_errors.append(f"Focus Traj record setup: {exc}")
            focus_file = None

    def _record_focus(row):
        """Persist one decision immediately, before a possible dispersion call."""
        focus_records.append(row)
        if not focus_file:
            return
        try:
            with open(focus_file, "a", encoding="utf-8", newline="\n") as fh:
                fh.write("\t".join([
                    str(row.get("start_utc", "")), str(row.get("status", "")),
                    "1" if row.get("potential") else "0",
                    str(row.get("reason") or row.get("error") or "").replace("\t", " "),
                    str(row.get("nearest_km", "")), str(row.get("bearing_deg", "")),
                    str(row.get("alignment_deg", ""))]) + "\n")
                fh.flush()
        except Exception as exc:
            archive_errors.append(f"Focus Traj record {row.get('start_utc', '')}: {exc}")

    def _register_archived_dose(stamp, archive, cumulative_path, dose):
        nonlocal dose_runs, dose_errors
        try:
            if not dose.get("ok"):
                dose_errors += 1
                return None
            dose_runs += 1
            run_dose[stamp] = {"global": dose.get("global_max"),
                               "receptor": dose.get("receptor_max")}
            for di, value in dose["district_max"].items():
                dist_dose_max[di] = max(dist_dose_max.get(di, 0.0), value)
            dose_scenarios.append({
                "id": f"dose_{len(dose_scenarios) + 1:05d}",
                "start_utc": stamp, "npp": archive.get("npp", str(name)),
                "met": archive.get("met", str(source)),
                "global_max_msv": dose.get("global_max"),
                "receptor_max_msv": dose.get("receptor_max"),
                "dose_record_utc": dose.get("record_utc"),
                "label": f"{archive.get('npp', name)} | {archive.get('met', source)} | {stamp} UTC",
                "path": os.path.abspath(cumulative_path)})
            return dose
        except Exception:
            dose_errors += 1
            return None

    def _register_rate_scenario(stamp, archive, date_file, explicit_path=None):
        """Keep only a validated lightweight reference; parse DG after user selection."""
        rate_path = (explicit_path or (archive.get("rate_index") or {}).get(date_file)
                     or os.path.join(str(archive.get("rate") or ""), date_file))
        if not rate_path or not os.path.isfile(rate_path):
            return None
        real_path = os.path.normcase(os.path.abspath(rate_path))
        if real_path in rate_scenario_paths:
            return None
        rate_scenario_paths.add(real_path)
        npp_name = str(archive.get("npp") or name)
        met_name = str(archive.get("met") or source)
        row = {"id": f"rate_{len(rate_scenarios) + 1:05d}",
               "location_id": f"{npp_name}|||{met_name}",
               "location_label": f"{npp_name} / {met_name}",
               "start_utc": stamp, "npp": npp_name, "met": met_name,
               "label": f"{npp_name} | {met_name} | {stamp} UTC",
               "path": os.path.abspath(rate_path)}
        rate_scenarios.append(row)
        return row

    def _load_archived_dose(stamp, archive, date_file):
        cumulative_path = ((archive.get("cumulative_index") or {}).get(date_file)
                           or os.path.join(archive["cumulative"], date_file))
        if not os.path.isfile(cumulative_path):
            return None
        dose = read_archived_cumulative_dose(
            cumulative_path, D, bbox, district_assigner=_assign_district_points)
        return _register_archived_dose(stamp, archive, cumulative_path, dose)

    run_index = 0
    for t in planned_starts:
        run_index += 1
        ymd = t.strftime("%Y%m%d"); hh = t.hour
        stamp = t.strftime("%Y-%m-%d %H:%M")
        date_file = f"{ymd}_{hh:02d}.txt"
        progress("date", "Checking existing files for this starting date.",
                 stamp, current=run_index, total=n_steps)
        if import_data:
            # Constant-time manifest lookup. Rejected and missing dates exit
            # here before any weather, CDUMP, cumulative-dose or rate-dose work.
            existing_matches = list(accepted_matches_by_name.get(date_file, ()))
            if not existing_matches:
                filtered_count = filtered_counts_by_name.get(date_file, 0)
                filtered_status = "filtered_small_file" if filtered_count else "missing_archive"
                saved.append((stamp, None, None, filtered_status))
                message = (f"FILTERED — {filtered_count} CDUMP file(s) below "
                           f"{min_import_file_kb:,.0f} kB; matching cumulative/rate dose skipped."
                           if filtered_count else
                           "MISSING — no date-matched CDUMP in the selected folders.")
                progress("archive", message, stamp, status="warning",
                         current=run_index, total=n_steps)
                continue
            progress("weather", "Loading source-weather predictors for accepted date.",
                     stamp, current=run_index, total=n_steps)
            predictor_npps = set()
            for archive, _existing_path in existing_matches:
                npp_name = str(archive.get("npp") or name)
                npp_key = _npp_key(npp_name)
                if npp_key in predictor_npps:
                    continue
                predictor_npps.add(npp_key)
                predictor_key = (stamp, _npp_key(npp_name))
                if predictor_key not in run_pred:
                    run_pred[predictor_key] = _src_predictors(t, npp_name)
        else:
            progress("weather", "Loading source-weather predictors for this date.",
                     stamp, current=run_index, total=n_steps)
            run_pred[(stamp, _npp_key(name))] = _src_predictors(t, name)
            existing_matches = []
            for candidate_archive in reuse_archives:
                candidate_path = os.path.join(candidate_archive["cdump"], date_file)
                if os.path.isfile(candidate_path):
                    existing_matches.append((candidate_archive, candidate_path))
                    break
        crosses_calendar_year = t.year != (t + dt.timedelta(hours=int(run_hours))).year
        if existing_matches and crosses_calendar_year and not import_data:
            # A pre-fix cross-year cumulative file may contain con2rem's year
            # rollover overflow.  Do not silently reuse it: rerun this date so
            # the safe conversion path can create a traceable replacement.
            verified_matches = []
            for archive, existing_path in existing_matches:
                cumulative_path = ((archive.get("cumulative_index") or {}).get(date_file)
                                   or os.path.join(archive["cumulative"], date_file))
                if _verified_cross_year_dose_archive(cumulative_path):
                    verified_matches.append((archive, existing_path))
            if not verified_matches:
                existing_matches = []
                progress("archive",
                         "LEGACY CROSS-YEAR DOSE — existing CDUMP is not reused; "
                         "dispersion will be regenerated with rollover-safe dose conversion.",
                         stamp, status="warning", current=run_index, total=n_steps)
            else:
                existing_matches = verified_matches
        # Date-level reuse has priority over both Focus Traj and a fresh dispersion
        # run. This makes rerunning an overlapping date interval inexpensive.
        if existing_matches:
            for archive, existing_cdump in existing_matches:
                saved.append((stamp, existing_cdump, date_file, "reused"))
                real_cdump = _path_key(existing_cdump)
                protected_archive_paths.add(real_cdump)
                path_source[real_cdump] = {"npp": archive.get("npp", str(name)),
                                           "met": archive.get("met", str(source))}
                cumulative_path = ((archive.get("cumulative_index") or {}).get(date_file)
                                   or os.path.join(archive["cumulative"], date_file))
                valid_dose_archive = (not crosses_calendar_year or
                                      _verified_cross_year_dose_archive(cumulative_path))
                if valid_dose_archive:
                    _register_rate_scenario(stamp, archive, date_file)
                    if import_data and os.path.isfile(cumulative_path):
                        dose_requests.append((stamp, archive, cumulative_path, real_cdump))
                    else:
                        archived_dose = _load_archived_dose(stamp, archive, date_file)
                        if archived_dose:
                            dose_by_path[real_cdump] = archived_dose
                else:
                    progress("dose",
                             "LEGACY CROSS-YEAR DOSE REJECTED — activity/deposition remain "
                             "usable, but this archived dose must be regenerated.",
                             stamp, status="warning", current=run_index, total=n_steps)
            reused_dates.add(stamp)
            if focus_traj:
                _record_focus({"start_utc": stamp, "status": "REUSED",
                               "potential": True,
                               "reason": "existing CDUMP reused; trajectory and dispersion skipped"})
            progress("archive", f"EXISTING FILE — {len(existing_matches)} CDUMP file(s) reused; "
                     "trajectory and dispersion skipped.",
                     stamp, status="reused", current=run_index, total=n_steps)
            continue
        if focus_traj:
            progress("focus_traj", "Running trajectory screening before dispersion.",
                     stamp, status="running", current=run_index, total=n_steps)
            focus = run_focus_trajectory(src_lat, src_lon, t, run_hours, source,
                                         bbox, focus_buffer_km, 20.0)
            focus_row = {"start_utc": stamp, **focus}
            if not focus.get("ok"):
                focus_row["status"] = "TRAJECTORY ERROR"
                focus_trajectory_errors.add(stamp)
                saved.append((stamp, None, None, "trajectory_error"))
                _record_focus(focus_row)
                progress("focus_traj", "TRAJECTORY ERROR — " + str(focus.get("error", "unknown error")),
                         stamp, status="error", current=run_index, total=n_steps)
                continue
            if not focus.get("potential"):
                focus_row["status"] = "NOT REACH"
                focus_rejected.add(stamp)
                saved.append((stamp, None, None, "focus_rejected"))
                _record_focus(focus_row)
                progress("focus_traj",
                         "NOT REACH — " + str(focus.get("reason", "outside receptor corridor")) +
                         "; dispersion skipped.", stamp, status="not_reach",
                         current=run_index, total=n_steps)
                continue
            focus_label = "REACH" if focus.get("exact") else "PROBABLE"
            focus_row["status"] = focus_label
            _record_focus(focus_row)
            detail = str(focus.get("reason", "trajectory has receptor potential"))
            if focus.get("nearest_km") is not None:
                detail += f", nearest {focus['nearest_km']} km"
            progress("focus_traj", f"{focus_label} — {detail}. Status saved; dispersion will run next.",
                     stamp, status="reach", current=run_index, total=n_steps)
        progress("dispersion", "Running HYSPLIT dispersion for this date.",
                 stamp, status="running", current=run_index, total=n_steps)
        res = run_hysplit_dispersion(src_lat, src_lon, name, country, tgt, ymd, hh,
                                     int(run_hours), source, 20.0, grid_res, grid_span,
                                     int(out_every), nuclides, numpar, maxpar, False,
                                     render=False)
        if res.get("ok") and os.path.exists(cdump_txt):
            fname = f"cdump_{safe}_{ymd}{hh:02d}.txt"
            dst = os.path.join(multi_tmp, fname)
            try:
                shutil.copy(cdump_txt, dst)
                saved.append((stamp, dst, fname, "generated"))
                generated_dates.add(stamp)
                path_source[_path_key(dst)] = {"npp": str(name), "met": str(source)}
                progress("dispersion", "DISPERSION COMPLETE — converting and collecting outputs.",
                         stamp, status="complete", current=run_index, total=n_steps)
                if archive_txt:
                    try:
                        shutil.copy2(cdump_txt, os.path.join(archive_dirs["cdump"], date_file))
                        archive_files["cdump"] += 1
                    except Exception as _e:
                        archive_errors.append(f"{stamp} CDUMP: {_e}")
                if D or relate_weather or archive_txt:  # DG is replaced by the next simulation
                    progress("dose", "Running DG rate conversion and cumulative-dose integration.",
                             stamp, status="running", current=run_index, total=n_steps)
                    try:
                        _cd = dg_cumulative_district_max(
                            D, out_every, "DG_MULTI", bbox=bbox, include_grid=True)
                        if _cd.get("ok"):
                            dose_runs += 1
                            run_dose[stamp] = {"global": _cd.get("global_max"),
                                               "receptor": _cd.get("receptor_max")}
                            for _di, _val in _cd["district_max"].items():
                                dist_dose_max[_di] = max(dist_dose_max.get(_di, 0.0), _val)
                            dose_by_path[_path_key(dst)] = _cd
                            # Always keep one compact cumulative-dose TXT in the
                            # multi temporary folder for on-demand contour viewing.
                            # It is removed automatically before the next run.
                            try:
                                map_path = os.path.join(
                                    multi_tmp, f"cumulative_{safe}_{ymd}_{hh:02d}.txt")
                                write_cumulative_dose_txt(
                                    map_path, name, t, out_every, run_hours,
                                    _cd.get("cumulative_grid", []),
                                    record_dt=_cd.get("end_utc"),
                                    conversion_method=_cd.get("conversion"))
                                dose_scenarios.append({
                                    "id": f"dose_{len(dose_scenarios) + 1:05d}",
                                    "start_utc": stamp, "npp": str(name),
                                    "met": str(source),
                                    "global_max_msv": _cd.get("global_max"),
                                    "receptor_max_msv": _cd.get("receptor_max"),
                                    "dose_record_utc": (_cd.get("end_utc").strftime("%Y-%m-%d %H:%M")
                                                        if isinstance(_cd.get("end_utc"), dt.datetime)
                                                        else None),
                                    "label": f"{name} | {source} | {stamp} UTC",
                                    "path": os.path.abspath(map_path)})
                            except Exception as _e:
                                archive_errors.append(f"{stamp} dose-map TXT: {_e}")
                            progress("dose", "DOSE COMPLETE — DG rate and cumulative dose collected.",
                                     stamp, status="complete", current=run_index,
                                     total=n_steps)
                            if archive_txt:
                                try:
                                    rate_ascii = _cd.get("rate_ascii")
                                    rate_path = (os.path.join(HYSPLIT_WORKING, rate_ascii)
                                                 if rate_ascii else None)
                                    if not rate_path or not os.path.isfile(rate_path):
                                        raise FileNotFoundError("DG rate ASCII was not produced")
                                    shutil.copy2(rate_path,
                                                 os.path.join(archive_dirs["rate_dose"], date_file))
                                    archive_files["rate_dose"] += 1
                                    _register_rate_scenario(
                                        stamp, {"npp": str(name), "met": str(source),
                                                "rate": archive_dirs["rate_dose"]},
                                        date_file,
                                        os.path.join(archive_dirs["rate_dose"], date_file))
                                except Exception as _e:
                                    archive_errors.append(f"{stamp} rate dose: {_e}")
                                try:
                                    cumulative_path = os.path.join(
                                        archive_dirs["cumulative_dose"], date_file)
                                    write_cumulative_dose_txt(
                                        cumulative_path, name, t, out_every, run_hours,
                                        _cd.get("cumulative_grid", []),
                                        record_dt=_cd.get("end_utc"),
                                        conversion_method=_cd.get("conversion"))
                                    archive_files["cumulative_dose"] += 1
                                except Exception as _e:
                                    archive_errors.append(f"{stamp} cumulative dose: {_e}")
                        else:
                            dose_errors += 1
                            progress("dose", "DOSE CONVERSION FAILED — " +
                                     str(_cd.get("error", "conversion failed")), stamp,
                                     status="error", current=run_index, total=n_steps)
                            if archive_txt:
                                archive_errors.append(f"{stamp} dose: {_cd.get('error', 'conversion failed')}")
                    except Exception as _e:
                        dose_errors += 1
                        if archive_txt:
                            archive_errors.append(f"{stamp} dose: {_e}")
            except Exception:
                saved.append((stamp, None, None, "dispersion_error"))
        else:
            saved.append((stamp, None, None, "dispersion_error"))
            progress("dispersion", "DISPERSION FAILED — no usable CDUMP was produced.",
                     stamp, status="error", current=run_index, total=n_steps)

    _mark_stage("file_discovery_or_simulation")
    if dose_requests:
        import concurrent.futures
        default_dose_workers = min(3, max(1, (os.cpu_count() or 2) // 2))
        try:
            dose_workers = int(os.environ.get("MULTI_IMPORT_WORKERS", default_dose_workers))
        except (TypeError, ValueError):
            dose_workers = default_dose_workers
        dose_workers = min(max(dose_workers, 1), 4)
        performance_info["dose_workers"] = dose_workers
        progress("dose_import", f"Reading {len(dose_requests):,} cumulative-dose file(s) "
                 f"with {dose_workers} bounded worker(s).", current=0,
                 total=len(dose_requests))

        def _read_dose_request(request):
            _stamp, _archive, _path, _real_cdump = request
            return read_archived_cumulative_dose(
                _path, districts=None, bbox=bbox, include_grid=True)

        from collections import deque
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=dose_workers, thread_name_prefix="dose-summary") as pool:
            request_iter = iter(enumerate(dose_requests, 1)); pending_dose = deque()
            for _ in range(dose_workers):
                try:
                    dose_index, request = next(request_iter)
                    pending_dose.append((dose_index, request,
                                         pool.submit(_read_dose_request, request)))
                except StopIteration:
                    break
            while pending_dose:
                dose_index, request, future = pending_dose.popleft()
                dose = future.result()
                try:
                    next_index, next_request = next(request_iter)
                    pending_dose.append((next_index, next_request,
                                         pool.submit(_read_dose_request, next_request)))
                except StopIteration:
                    pass
                stamp, archive, cumulative_path, real_cdump = request
                if dose.get("ok") and D:
                    dose_lats = np.asarray(dose["lats"], dtype=float)
                    dose_lons = np.asarray(dose["lons"], dtype=float)
                    dose_values = np.asarray(dose["doses"], dtype=float)
                    indices = _assign_district_points(dose_lats, dose_lons)
                    district_max = {}
                    valid = indices >= 0
                    if valid.any():
                        maxima = np.full(len(D), -np.inf)
                        np.maximum.at(maxima, indices[valid], dose_values[valid])
                        district_max = {di: float(value) for di, value in enumerate(maxima)
                                        if np.isfinite(value)}
                    dose["district_max"] = district_max
                    finite_dose = dose_values[np.isfinite(dose_values)]
                    positive_dose = finite_dose[finite_dose > 0]
                    dose["p95_msv"] = (float(np.quantile(positive_dose, .95))
                                       if positive_dose.size else 0.0)
                    dose["p99_msv"] = (float(np.quantile(positive_dose, .99))
                                       if positive_dose.size else 0.0)
                    dose["spatial_mean_positive_msv"] = (float(positive_dose.mean())
                                                         if positive_dose.size else 0.0)
                    if dose_values.size:
                        maximum_index = int(np.nanargmax(dose_values))
                        dose["maximum_location"] = {
                            "lat": float(dose_lats[maximum_index]),
                            "lon": float(dose_lons[maximum_index]),
                            "dose_msv": float(dose_values[maximum_index]),
                        }
                    dose_cell_area = ((111.32 * float(grid_res)) ** 2 *
                                      np.maximum(np.cos(np.deg2rad(dose_lats)), 0.0))
                    dose["area_above_levels_km2"] = {
                        f"{level:g}": float(dose_cell_area[dose_values >= level].sum())
                        for level in (1e-3, 1e-2, 1e-1, 1.0)
                    }
                dose.pop("lats", None); dose.pop("lons", None); dose.pop("doses", None)
                registered = _register_archived_dose(stamp, archive, cumulative_path, dose)
                if registered:
                    dose_by_path[real_cdump] = registered
                if dose_index == 1 or dose_index == len(dose_requests) or dose_index % 25 == 0:
                    progress("dose_import", "Cumulative-dose summaries loaded.", stamp,
                             current=dose_index, total=len(dose_requests))

    _mark_stage("dose_import")
    # run_hysplit_dispersion caches complete frame arrays for the interactive
    # single-dispersion slider. Multi-dispersion only needs the temporary ASCII
    # files below, so do not retain the final internal run in RAM.
    if had_previous_dispersion:
        _DISP_CACHE["last"] = previous_dispersion
    else:
        _DISP_CACHE.pop("last", None)

    # ---- phase 2: combine all saved ASCII files -> frequency ----
    progress("analysis", "Combining CDUMP ASCII files and calculating plume frequency.")
    from collections import Counter
    hit = Counter(); dist_hit = {}; dist_passage_hit = {}; timeline = []; coverage_timeline = []; files = []
    dist_dep_max = {}; dist_conc_max = {}; scenario_reached = []; scenario_arrival = []
    records = []          # per-run source weather + dispersion outcome (for correlation)
    relation_samples = [] # concentration-weighted plume centroid at each output frame
    relation_outcomes = {}
    scenario_areas = []   # plume footprint area for each successful scenario (km2)
    # Compact event-level audit retained only in the server cache.  It makes
    # bootstrap, threshold and holdout analyses possible without reading every
    # multi-gigabyte CDUMP archive again.
    event_district_records = []
    n_runs = 0; n_reach = 0; errors = 0

    def _discard_temp(path):
        if path and _path_key(path) in protected_archive_paths:
            return
        if path and os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _prefetched_analysis_items():
        """Yield ordered summaries while keeping at most N large files in RAM."""
        import concurrent.futures
        from collections import deque
        default_workers = min(3, max(1, (os.cpu_count() or 2) // 2))
        try:
            workers = int(os.environ.get("MULTI_IMPORT_WORKERS", default_workers))
        except (TypeError, ValueError):
            workers = default_workers
        workers = min(max(workers, 1), 6) if import_data else 1
        performance_info["workers"] = workers
        progress("analysis", f"Fast CDUMP reader active: {workers} bounded worker(s), "
                 "one compact scenario summary per worker.", current=0, total=len(saved))
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="cdump-summary")
        pending = deque(); source_iter = iter(enumerate(saved, 1))

        def submit_next():
            try:
                index, item = next(source_iter)
            except StopIteration:
                return False
            _stamp, _path, _fname, _status = item
            future = (executor.submit(fast_con2asc_summary, _path, grid_res,
                                      thr_frac, bool(relate_weather))
                      if _path and os.path.isfile(_path) else None)
            pending.append((index, item, future)); return True

        for _ in range(workers):
            if not submit_next():
                break
        try:
            while pending:
                index, item, future = pending.popleft()
                summary = future.result() if future is not None else None
                submit_next()
                yield index, item, summary
        finally:
            executor.shutdown(wait=True, cancel_futures=False)

    for analysis_index, (saved_item, fast_summary) in (
            (idx, (item, summary)) for idx, item, summary in _prefetched_analysis_items()):
        stamp, path, fname, status = saved_item
        if not path or not os.path.exists(path):
            if status == "focus_rejected":
                timeline.append((stamp, False)); coverage_timeline.append((stamp, 0.0))
                scenario_reached.append(set()); scenario_arrival.append({})
                relation_outcomes[stamp] = {
                    "start_utc": stamp, "reached": 0, "arrival_h": None,
                    "coverage_area_km2": 0.0, "max_air_global": None,
                    "max_dep_global": None, "max_dose_global_msv": None,
                    "max_air_receptor": None, "max_dep_receptor": None,
                    "max_dose_receptor_msv": None, "n_districts": 0}
                continue
            errors += 1; timeline.append((stamp, None)); coverage_timeline.append((stamp, None)); continue
        source_meta = path_source.get(_path_key(path),
                                      {"npp": str(name), "met": str(source)})
        npp_key = str(source_meta.get("npp") or name)
        met_key = str(source_meta.get("met") or source)
        relation_scenario = f"{_npp_key(npp_key)}|{met_key}|{stamp}"
        progress("analysis", "Reading vectorised dispersion summary.", stamp,
                 current=analysis_index, total=len(saved))
        if fast_summary and fast_summary.get("ok"):
            fields = fast_summary["fields"]
            # Keep the fast reader output as compact NumPy arrays.  The former
            # list(zip(...)) round-trip created one Python tuple per grid cell,
            # then immediately rebuilt six arrays from those tuples.  Across
            # thousands of CDUMPs that dominated CPU time and transient memory.
            la_arr = np.asarray(fast_summary["lats"], dtype=float)
            lo_arr = np.asarray(fast_summary["lons"], dtype=float)
            tot_arr = np.asarray(fast_summary["max_tot"], dtype=float)
            dep_arr = np.asarray(fast_summary["max_dep"], dtype=float)
            conc_arr = np.asarray(fast_summary["max_conc"], dtype=float)
            first_arr = np.asarray(fast_summary["first_frame"], dtype=int)
            cmax = float(fast_summary["cmax"])
            area_info = fast_summary["area_info"]
            species_arrays = fast_summary.get("species") or {}
            launch_dt = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M")
            if relate_weather:
                for fidx, frame_lat, frame_lon in fast_summary.get("frame_centroids", []):
                    relation_samples.append({"scenario": relation_scenario,
                        "datetime": launch_dt + dt.timedelta(hours=(fidx + 1) * float(out_every)),
                        "lat": float(frame_lat), "lon": float(frame_lon), "frame": fidx + 1})
        else:
            try:
                parsed = TRAJ.parse_con2asc_frames(path)
            except Exception:
                parsed = {"frames": [], "fields": []}
            frames = parsed["frames"]; fields = parsed["fields"]
            if not frames or not fields:
                errors += 1; timeline.append((stamp, None)); coverage_timeline.append((stamp, None)); _discard_temp(path); continue
            depf_fallback = next((fl for fl in fields if fl[-5:] == "00000"), None)
            acc = {}
            launch_dt = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M")
            for fidx, fr in enumerate(frames):
                frame_weight = 0.0; frame_lat = 0.0; frame_lon = 0.0
                for i in range(len(fr["lat"])):
                    tot = 0.0; dv = 0.0; cv = 0.0
                    for fld in fields:
                        vv = fr["data"].get(fld)
                        if vv is None:
                            continue
                        val = max(vv[i], 0.0); tot += val
                        if fld == depf_fallback:
                            dv = max(dv, val)
                        elif fld[-5:] != "00000":
                            cv = max(cv, val)
                    if tot > 0:
                        frame_weight += tot
                        frame_lat += float(fr["lat"][i]) * tot
                        frame_lon += float(fr["lon"][i]) * tot
                    key = (round(fr["lat"][i], 2), round(fr["lon"][i], 2))
                    cur = acc.get(key)
                    if cur is None:
                        acc[key] = [fr["lat"][i], fr["lon"][i], tot, dv, cv,
                                    (fidx if tot > 0 else None)]
                    else:
                        cur[2] = max(cur[2], tot); cur[3] = max(cur[3], dv); cur[4] = max(cur[4], cv)
                        if tot > 0 and cur[5] is None:
                            cur[5] = fidx
                if relate_weather and frame_weight > 0:
                    relation_samples.append({"scenario": relation_scenario,
                        "datetime": launch_dt + dt.timedelta(hours=(fidx + 1) * float(out_every)),
                        "lat": frame_lat / frame_weight, "lon": frame_lon / frame_weight,
                        "frame": fidx + 1})
            pts = [v for v in acc.values() if (v[2] > 0 or v[3] > 0 or v[4] > 0)]
            cmax = max((v[2] for v in pts), default=0.0)
            area_info = hysplit_plume_coverage_area(frames, fields, grid_res, thr_frac)
            la_arr = np.asarray([v[0] for v in pts], dtype=float)
            lo_arr = np.asarray([v[1] for v in pts], dtype=float)
            tot_arr = np.asarray([v[2] for v in pts], dtype=float)
            dep_arr = np.asarray([v[3] for v in pts], dtype=float)
            conc_arr = np.asarray([v[4] for v in pts], dtype=float)
            first_arr = np.asarray(
                [-1 if v[5] is None else int(v[5]) for v in pts], dtype=int)
            species_arrays = {}
        contribution = npp_contribution_raw.setdefault(npp_key, {
            "npp": npp_key, "met": set(), "runs": 0, "events_reached": 0,
            "districts": set(), "dose_observations": [], "timeline": []})
        contribution["met"].add(str(source_meta.get("met") or source))
        contribution["runs"] += 1
        files.append(fname)
        depf = next((fl for fl in fields if fl[-5:] == "00000"), None)
        scenario_areas.append(area_info["area_km2"])
        coverage_timeline.append((stamp, area_info["area_km2"]))
        if activity_min > 0:
            passage_mask = conc_arr >= float(activity_min)
        else:
            passage_mask = ((tot_arr >= cmax * float(thr_frac))
                            if cmax > 0 else np.zeros(la_arr.size, dtype=bool))
        # One integer key instead of a Python (lat, lon) tuple cuts the global
        # frequency counter's object count roughly in half. Coordinates are
        # preserved at the dashboard's existing 0.01-degree precision.
        lat_key = np.rint(la_arr * 100.0).astype(np.int64, copy=False)
        lon_key = np.rint(lo_arr * 100.0).astype(np.int64, copy=False)
        encoded_grid = ((lat_key + 10000) * 100000 + (lon_key + 20000))
        hit.update(encoded_grid.tolist())
        if bbox:
            receptor_mask = ((la_arr >= bbox[0]) & (la_arr <= bbox[1]) &
                             (lo_arr >= bbox[2]) & (lo_arr <= bbox[3]))
        else:
            receptor_mask = np.zeros(la_arr.size, dtype=bool)
        reached = bool(np.any(receptor_mask & passage_mask))
        bmt = float(tot_arr[receptor_mask].max()) if receptor_mask.any() else 0.0
        bmd = float(dep_arr[receptor_mask].max()) if receptor_mask.any() else 0.0
        bmc = float(conc_arr[receptor_mask].max()) if receptor_mask.any() else 0.0
        gmd = float(dep_arr.max()) if dep_arr.size else 0.0
        gmc = float(conc_arr.max()) if conc_arr.size else 0.0
        receptor_arrival_h = None
        if bbox and cmax > 0:
            receptor_frames = first_arr[receptor_mask & passage_mask & (first_arr >= 0)]
            if receptor_frames.size:
                receptor_arrival_h = (int(receptor_frames.min()) + 1) * float(out_every)
        reached_set = set(); passage_reached_set = set(); arr_map = {}
        dep_by_district = np.full(len(D), np.nan, dtype=float)
        conc_by_district = np.full(len(D), np.nan, dtype=float)
        district_index = np.full(la_arr.size, -1, dtype=int)
        if D and la_arr.size:
            idx = _assign_district_points(la_arr, lo_arr)
            district_index = idx
            valid_district = idx >= 0
            if valid_district.any():
                # Reduce all grid points to at most 144 district values in C.
                # This replaces the former Python loop over every Malaysian
                # cell in every scenario.
                dep_by_district = np.full(len(D), -np.inf, dtype=float)
                conc_by_district = np.full(len(D), -np.inf, dtype=float)
                np.maximum.at(dep_by_district, idx[valid_district], dep_arr[valid_district])
                np.maximum.at(conc_by_district, idx[valid_district], conc_arr[valid_district])
                for di in np.flatnonzero(np.isfinite(dep_by_district)):
                    value = float(dep_by_district[di])
                    if value > dist_dep_max.get(int(di), -1.0):
                        dist_dep_max[int(di)] = value
                for di in np.flatnonzero(np.isfinite(conc_by_district)):
                    value = float(conc_by_district[di])
                    if value > dist_conc_max.get(int(di), -1.0):
                        dist_conc_max[int(di)] = value
                arrival_cells = valid_district & passage_mask & (first_arr >= 0)
                if arrival_cells.any():
                    first_by_district = np.full(len(D), np.iinfo(np.int32).max,
                                                dtype=np.int64)
                    np.minimum.at(first_by_district, idx[arrival_cells],
                                  first_arr[arrival_cells])
                    arr_map = {
                        int(di): (int(first_by_district[di]) + 1) * float(out_every)
                        for di in np.flatnonzero(first_by_district < np.iinfo(np.int32).max)
                    }
                dep_by_district[~np.isfinite(dep_by_district)] = np.nan
                conc_by_district[~np.isfinite(conc_by_district)] = np.nan
            # District passage follows the shared absolute activity criterion.
            # When the global value is zero, retain the former relative rule.
            if passage_mask.any():
                passage_idx = idx[passage_mask]
                passage_reached_set = set(i for i in passage_idx if i >= 0)
                for di in passage_reached_set:
                    dist_passage_hit[di] = dist_passage_hit.get(di, 0) + 1
                    dist_hit[di] = dist_hit.get(di, 0) + 1
            reached_set = set(passage_reached_set)
        # J2 and ERMS placement use the same thresholded passage definition as
        # the district frequency, never numerical plume tails.
        scenario_reached.append(passage_reached_set)
        scenario_arrival.append(arr_map)
        contribution["events_reached"] += int(reached)
        contribution["timeline"].append((stamp, bool(reached),
                                         str(source_meta.get("met") or source)))
        contribution["districts"].update(passage_reached_set)
        for di in passage_reached_set:
            by_npp = dist_npp_passage.setdefault(di, {})
            by_npp[npp_key] = by_npp.get(npp_key, 0) + 1
        path_dose = dose_by_path.get(_path_key(path)) or {}
        district_dose = path_dose.get("district_max") or {}
        if path_dose.get("ok"):
            dose_scenario_count += 1
            for di, raw_dose in district_dose.items():
                if not isinstance(raw_dose, (int, float)):
                    continue
                value = max(float(raw_dose), 0.0)
                dist_dose_sum[di] = dist_dose_sum.get(di, 0.0) + value
                dist_dose_sumsq[di] = dist_dose_sumsq.get(di, 0.0) + value * value
                previous = dist_dose_date.get(di)
                if previous is None or value > previous["value"]:
                    dose_record_utc = path_dose.get("record_utc")
                    if not dose_record_utc and isinstance(path_dose.get("end_utc"), dt.datetime):
                        dose_record_utc = path_dose["end_utc"].strftime("%Y-%m-%d %H:%M")
                    dist_dose_date[di] = {"value": value, "start_utc": stamp,
                                          "start_accident_date": stamp[:10],
                                          "dose_record_utc": dose_record_utc,
                                          "npp": npp_key}
                by_npp = dist_npp_dose_max.setdefault(di, {})
                by_npp[npp_key] = max(by_npp.get(npp_key, 0.0), value)
        contribution["dose_observations"].extend(
            float(district_dose[di]) for di in passage_reached_set
            if isinstance(district_dose.get(di), (int, float)) and district_dose[di] > 0)

        # Sensitivity levels are relative to the dashboard's common threshold T.
        # In legacy-relative mode T is scenario-specific (thr_frac x peak); in
        # absolute mode it is the user-entered Bq/m3 value.  Areas are computed
        # from unique peak-concentration grid cells, not from row counts.
        base_threshold = (float(activity_min) if activity_min > 0 else
                          float(cmax) * float(thr_frac))
        cell_area_km2 = ((111.32 * float(grid_res)) ** 2 *
                         np.maximum(np.cos(np.deg2rad(la_arr)), 0.0))
        threshold_metrics = {}
        for threshold_label, multiplier in (("0.1T", 0.1), ("T", 1.0), ("10T", 10.0)):
            threshold_value = base_threshold * multiplier
            qualified = ((conc_arr >= threshold_value) if threshold_value > 0 else
                         (conc_arr > 0))
            receptor_qualified = qualified & receptor_mask
            qualified_districts = set(int(value) for value in district_index[qualified]
                                      if int(value) >= 0)
            threshold_metrics[threshold_label] = {
                "threshold_bq_m3": float(threshold_value),
                "reached_receptor": bool(receptor_qualified.any()),
                "affected_area_global_km2": float(cell_area_km2[qualified].sum()),
                "affected_area_receptor_km2": float(cell_area_km2[receptor_qualified].sum()),
                "districts": sorted(qualified_districts),
            }

        species_district = {}
        for species_code, species_values in species_arrays.items():
            species_dep = np.asarray(species_values.get("max_dep", []), dtype=float)
            species_conc = np.asarray(species_values.get("max_conc", []), dtype=float)
            dep_maxima = np.full(len(D), -np.inf, dtype=float)
            conc_maxima = np.full(len(D), -np.inf, dtype=float)
            valid = district_index >= 0
            if valid.any() and species_dep.size == la_arr.size:
                np.maximum.at(dep_maxima, district_index[valid], species_dep[valid])
            if valid.any() and species_conc.size == la_arr.size:
                np.maximum.at(conc_maxima, district_index[valid], species_conc[valid])
            species_district[species_code] = {
                "district_dep_max": {int(di): float(value) for di, value
                                     in enumerate(dep_maxima) if np.isfinite(value)},
                "district_conc_max": {int(di): float(value) for di, value
                                      in enumerate(conc_maxima) if np.isfinite(value)},
                "global_max_dep": float(species_values.get("global_max_dep") or 0.0),
                "global_max_conc": float(species_values.get("global_max_conc") or 0.0),
                "receptor_max_dep": (float(species_dep[receptor_mask].max())
                                     if receptor_mask.any() and species_dep.size == la_arr.size else 0.0),
                "receptor_max_conc": (float(species_conc[receptor_mask].max())
                                      if receptor_mask.any() and species_conc.size == la_arr.size else 0.0),
            }

        event_district_records.append({
            "start_utc": stamp, "npp": npp_key, "met": met_key,
            "archive_status": status, "cdump_path": os.path.abspath(path),
            "cdump_size_bytes": os.path.getsize(path),
            "base_threshold_mode": reach_setting.get("mode"),
            "base_threshold_bq_m3": base_threshold,
            "reached_receptor": bool(reached), "arrival_h": receptor_arrival_h,
            "coverage_area_km2": float(area_info["area_km2"]),
            "global_max_conc": gmc, "receptor_max_conc": bmc,
            "global_max_dep": gmd, "receptor_max_dep": bmd,
            "global_max_dose_msv": path_dose.get("global_max"),
            "receptor_max_dose_msv": path_dose.get("receptor_max"),
            "activity_p99": (float(np.quantile(conc_arr[conc_arr > 0], .99))
                             if np.any(conc_arr > 0) else 0.0),
            "activity_spatial_mean_positive": (float(conc_arr[conc_arr > 0].mean())
                                               if np.any(conc_arr > 0) else 0.0),
            "deposition_p99": (float(np.quantile(dep_arr[dep_arr > 0], .99))
                               if np.any(dep_arr > 0) else 0.0),
            "deposition_spatial_mean_positive": (float(dep_arr[dep_arr > 0].mean())
                                                 if np.any(dep_arr > 0) else 0.0),
            "dose_p95_msv": path_dose.get("p95_msv"),
            "dose_p99_msv": path_dose.get("p99_msv"),
            "dose_spatial_mean_positive_msv": path_dose.get("spatial_mean_positive_msv"),
            "dose_maximum_location": path_dose.get("maximum_location"),
            "dose_area_above_levels_km2": path_dose.get("area_above_levels_km2") or {},
            "district_conc_max": {int(di): float(value) for di, value
                                  in enumerate(conc_by_district) if np.isfinite(value)},
            "district_dep_max": {int(di): float(value) for di, value
                                 in enumerate(dep_by_district) if np.isfinite(value)},
            "district_dose_msv": {int(di): float(value) for di, value
                                  in district_dose.items()
                                  if isinstance(value, (int, float))},
            "passage_districts": sorted(int(di) for di in passage_reached_set),
            "threshold_metrics": threshold_metrics,
            "radionuclides": species_district,
        })
        n_runs += 1; n_reach += int(reached)
        timeline.append((stamp, bool(reached)))
        pred = run_pred.get((stamp, _npp_key(npp_key)))
        dose_row = ({"global": path_dose.get("global_max"),
                     "receptor": path_dose.get("receptor_max")}
                    if path_dose.get("ok") else run_dose.get(stamp, {}))
        relation_outcomes[relation_scenario] = {
            "start_utc": stamp, "reached": int(reached),
            "arrival_h": receptor_arrival_h,
            "coverage_area_km2": area_info["area_km2"],
            "max_air_global": gmc, "max_dep_global": gmd,
            "max_dose_global_msv": dose_row.get("global"),
            "max_air_receptor": (bmc if reached else None),
            "max_dep_receptor": (bmd if reached else None),
            "max_dose_receptor_msv": (dose_row.get("receptor") if reached else None),
            "n_districts": len(reached_set)}
        if pred:                          # join source weather with this run's outcome
            records.append({**pred, "accident_date": stamp, "npp": npp_key,
                            "met": str(source_meta.get("met") or source),
                            "analysis_unit": f"{_npp_key(npp_key)}|{stamp}",
                            "coverage_area_km2": area_info["area_km2"],
                            "reached": int(reached),
                            "n_districts": len(reached_set),
                            "max_conc": bmc, "max_dep": bmd, "max_tot": bmt})
        _discard_temp(path)

    _mark_stage("cdump_analysis")
    if n_runs == 0:
        focus_summary = {"enabled": bool(focus_traj),
                         "screened": n_steps - len(focus_trajectory_errors),
                         "selected": sum(row.get("status") in ("REACH", "PROBABLE", "REUSED")
                                         for row in focus_records),
                         "rejected": len(focus_rejected),
                         "trajectory_errors": len(focus_trajectory_errors),
                         "reused_existing": len(reused_dates),
                         "generated": len(generated_dates),
                         "buffer_km": float(focus_buffer_km),
                         "angle_buffer_deg": 20.0, "file": focus_file}
        message = (f"No imported CDUMP passed the minimum file-size filter of "
                   f"{min_import_file_kb:,.0f} kB; {len(filtered_small_cdump_files)} "
                   "small file(s), together with their matching cumulative/rate dose, "
                   "were excluded."
                   if import_data and filtered_small_cdump_files else
                   "Focus Traj completed, but no date had probable receptor-country "
                   "potential; no dispersion run was required."
                   if focus_traj and focus_rejected and not focus_trajectory_errors else
                   "No dispersion ASCII files were produced (hycs_std is Windows-only).")
        progress("complete", message, status="warning", done=True)
        return {"error": message, "n_planned": n_steps,
                "frequency_denominator": expected_archive_slots,
                "import_data": {"enabled": bool(import_data),
                                "min_file_size_kb": min_import_file_kb,
                                "filtered_small_files": len(filtered_small_cdump_files),
                                "filtered_examples": filtered_small_cdump_files[:20]},
                "focus_traj": focus_summary}
    frequency_denominator = expected_archive_slots
    progress("frequency", "Calculating frequency against all scheduled start slots, "
             "including missing, failed and Focus-Traj-rejected scenarios.")
    freq = n_reach / max(frequency_denominator, 1)
    hit_keys = np.fromiter(hit.keys(), dtype=np.int64, count=len(hit))
    lats = ((hit_keys // 100000) - 10000).astype(float) / 100.0
    lons = ((hit_keys % 100000) - 20000).astype(float) / 100.0
    denominator = max(frequency_denominator, 1)
    fr_vals = np.fromiter((hit[int(key)] / denominator for key in hit_keys),
                          dtype=float, count=hit_keys.size)
    union_coverage = RD.plume_coverage_area_km2(
        lats, lons, fr_vals, dlat=float(grid_res), dlon=float(grid_res), threshold_frac=0.0)
    mean_scenario_area = (sum(scenario_areas) / len(scenario_areas)) if scenario_areas else 0.0
    std_scenario_area = float(np.std(scenario_areas)) if scenario_areas else 0.0
    max_scenario_area = max(scenario_areas, default=0.0)
    freq_png = RD.plot_frequency_map(lats, lons, fr_vals, (src_lat, src_lon), tgt, name, country)
    tl_png = RD.plot_reach_timeline(timeline, name, country)
    area_png = RD.plot_coverage_vs_accident_date(
        coverage_timeline, name, threshold_pct=float(thr_frac) * 100.0)
    _mark_stage("frequency_and_core_figures")
    # Dose is never substituted with a DCF screening estimate: it must come from
    # the scenario DG rate frames integrated over time.
    dose_final = {di: float(v) for di, v in dist_dose_max.items()
                  if isinstance(v, (int, float)) and v > 0}

    def _val(d, di):                             # deposition / air-conc: always numeric
        v = d.get(di, 0.0)
        v = float(v) if isinstance(v, (int, float)) else 0.0
        return round(max(v, 0.0), 6)
    def _dose(di):
        v = dose_final.get(di)
        return round(float(v), 6) if isinstance(v, (int, float)) and v > 0 else None
    dist_freq = []
    # ---- risk index (RI) + greedy ERMS optimization (formal methodology) ----
    progress("districts", "Running district assignment, passage frequency and dose analysis.")
    erms = load_erms(); popmap = load_population()
    # The primary robustness row controls the main layout's useful-coverage
    # radius. Redundancy separation remains the fixed 100 km methodology rule.
    normalized_erms_weights = normalize_erms_weight_sets(
        erms_weight_sets, include_j3=bool(erms_include_j3))
    primary_erms_weight = normalized_erms_weights[0]
    D_MIN_KM = 100.0
    if stored_erms_layout:
        stored_weights = stored_erms_layout.get("weights") or {}
        erms_include_j3 = bool(stored_erms_layout.get("include_j3", True))
        primary_erms_weight = normalize_erms_weight_sets([{
            "name": stored_erms_layout.get("name") or "Stored ERMS",
            "alpha": stored_weights.get("alpha", .5),
            "beta": stored_weights.get("beta", .4),
            "gamma": stored_weights.get("gamma", .1),
            "coverage_radius_km": stored_erms_layout.get("coverage_radius_km", 100.0)}],
            include_j3=erms_include_j3)[0]
        D_MIN_KM = float(stored_erms_layout.get("d_min_km", 100.0))
    R_c = float(primary_erms_weight.get("coverage_radius_km", 100.0))
    Mn = len(D)
    centroids = []
    for d in D:
        cx, cy = DIST._centroid(d)          # (lon, lat)
        centroids.append((cy, cx))          # (lat, lon)
    # Strict passage frequency: a district counts only when its plume value is
    # >= thr_frac of that scenario's peak. RI is not applicable when P == 0.
    P = [dist_passage_hit.get(i, 0) / max(frequency_denominator, 1) for i in range(Mn)]
    E = [(dose_final.get(i, 0.0) or 0.0) for i in range(Mn)]  # max cumulative dose from DG
    eligible_source = [p > 0.0 for p in P]
    try:
        distance_analysis, district_distance, distance_png = district_passage_distance_analysis(
            D, centroids, dist_passage_hit, frequency_denominator, src_lat, src_lon, name,
            threshold_frac=thr_frac)
    except Exception as _e:
        distance_analysis = {"ok": False, "error": str(_e)}
        district_distance = []; distance_png = None
    # GADM still labels today's Tangkak district by its former name, Ledang.
    pop_alias = {"ledang": "tangkak"}
    Pop = [popmap.get(D[i]["name"].lower(),
                      popmap.get(pop_alias.get(D[i]["name"].lower(), ""), 0.0))
           for i in range(Mn)]

    progress("npp_contribution", "Calculating frequency, reach events, population and dose by NPP.")
    npp_comparison = []
    npp_timeline_rows = []
    for npp_name, raw in npp_contribution_raw.items():
        denominator = max(int(expected_slots_by_npp.get(npp_name, n_steps)), 1)
        doses = [float(value) for value in raw["dose_observations"]
                 if isinstance(value, (int, float)) and value > 0]
        affected_indices = sorted(di for di in raw["districts"] if 0 <= di < len(Pop))
        population_affected = int(round(sum(float(Pop[di] or 0.0)
                                            for di in affected_indices)))
        npp_comparison.append({
            "npp": npp_name, "met": sorted(raw["met"]),
            "runs": int(raw["runs"]), "frequency_denominator": denominator,
            "events_reached": int(raw["events_reached"]),
            "reach_frequency": (float(raw["events_reached"]) / denominator
                                if denominator else 0.0),
            "population_affected": population_affected,
            "districts_affected": len(affected_indices),
            "maximum_dose_msv": max(doses, default=None),
            "mean_dose_msv": (float(np.mean(doses)) if doses else None),
            "std_dose_msv": (float(np.std(doses)) if doses else None),
            "dose_observations": len(doses)})
        for timeline_stamp, timeline_reached, timeline_met in raw["timeline"]:
            npp_timeline_rows.append({"npp": npp_name, "met": timeline_met,
                                      "start_utc": timeline_stamp,
                                      "reached": int(bool(timeline_reached))})
    npp_comparison.sort(key=lambda row: (-row["reach_frequency"],
                                         -row["events_reached"], row["npp"]))
    npp_comparison_png = plot_npp_contribution(npp_comparison)
    if len(npp_comparison) > 1:
        progress("npp_timeline", "Rendering a separate reach timeline for each selected NPP.")
        per_npp_timeline_png = plot_npp_reach_timelines(npp_contribution_raw, country)
        if per_npp_timeline_png:
            tl_png = per_npp_timeline_png
        progress("npp_timeline", "Per-NPP reach timelines complete.", status="complete")
    progress("npp_contribution", f"NPP contribution chart complete for "
             f"{len(npp_comparison)} source(s).", status="complete")

    def _norm_eligible(arr, mask):
        """Min-max normalise applicable districts; ineligible values stay zero."""
        out = [0.0] * len(arr)
        vals = [float(arr[i]) for i in range(len(arr)) if mask[i]]
        if not vals:
            return out
        lo = min(vals); hi = max(vals)
        if hi > lo:
            for i in range(len(arr)):
                if mask[i]:
                    out[i] = (float(arr[i]) - lo) / (hi - lo)
        elif hi > 0:
            for i in range(len(arr)):
                if mask[i]:
                    out[i] = 1.0
        return out
    Pn = _norm_eligible(P, eligible_source)
    En = _norm_eligible(E, eligible_source)
    Popn = _norm_eligible(Pop, eligible_source)
    # District-risk weights are intentionally independent of the J1/J2/J3
    # ERMS-objective weights.  Keep the supplied values literal so a named
    # sensitivity case can be reproduced exactly (even when its sum is not 1).
    w_p = max(float(risk_weight_frequency), 0.0)
    w_d = max(float(risk_weight_dose), 0.0)
    w_pop = max(float(risk_weight_population), 0.0)
    RI_source = [(w_p * Pn[i] + w_d * En[i] + w_pop * Popn[i])
                 if eligible_source[i] else 0.0 for i in range(Mn)]

    # Keep one latest source-specific result per NPP. Successive NPP runs in the
    # same session are averaged exactly as RI_combined = mean_n(RI_i,n).
    source_key = f"{safe}|{float(src_lat):.5f}|{float(src_lon):.5f}"
    if Mn:
        _MULTI_SOURCE_RISK[source_key] = {
            "name": name, "lat": float(src_lat), "lon": float(src_lon),
            "RI": RI_source, "P": P, "E": E, "Pn": Pn, "En": En,
            "scenarios": [set(s) for s in scenario_reached]
        }
    source_results = list(_MULTI_SOURCE_RISK.values()) if Mn else []
    n_risk_sources = len(source_results)
    RI = ([sum(s["RI"][i] for s in source_results) / n_risk_sources for i in range(Mn)]
          if n_risk_sources else [])
    Pn_combined = ([sum(s["Pn"][i] for s in source_results) / n_risk_sources for i in range(Mn)]
                   if n_risk_sources else [])
    En_combined = ([sum(s["En"][i] for s in source_results) / n_risk_sources for i in range(Mn)]
                   if n_risk_sources else [])
    P_combined = ([sum((s.get("P") or s.get("Pn") or [0.0] * Mn)[i]
                       for s in source_results) / n_risk_sources for i in range(Mn)]
                  if n_risk_sources else [])
    E_combined = ([max((s.get("E") or [0.0] * Mn)[i] for s in source_results)
                   for i in range(Mn)] if n_risk_sources else [])
    eligible_combined = [p > 0.0 for p in P_combined]
    RI = [RI[i] if eligible_combined[i] else 0.0 for i in range(Mn)]
    combined_scenarios = [reached for s in source_results for reached in s["scenarios"]]

    average_dose = [(dist_dose_sum.get(i, 0.0) / dose_scenario_count
                     if dose_scenario_count > 0 else 0.0) for i in range(Mn)]
    std_dose = [(math.sqrt(max(dist_dose_sumsq.get(i, 0.0) / dose_scenario_count
                               - average_dose[i] ** 2, 0.0))
                 if dose_scenario_count > 0 else 0.0) for i in range(Mn)]
    zone_analysis = build_zone_assessment(
        D, P, Pop, max_doses=E, mean_doses=average_dose,
        risk_indices=RI_source,
        max_deposition=[float(dist_dep_max.get(i, 0.0) or 0.0) for i in range(Mn)],
        max_concentration=[float(dist_conc_max.get(i, 0.0) or 0.0) for i in range(Mn)],
        scenario_reached=scenario_reached,
        frequency_denominator=frequency_denominator)
    zone_png = plot_zone_assessment(
        zone_analysis, "Multi-dispersion district impact by preset zone")
    top_district_rankings, zone_metric_distribution = build_top_district_rankings(
        D, P, E, Pop, limit=10)
    top_district_png = plot_top_district_rankings(top_district_rankings)
    zone_metric_distribution_png = plot_zone_metric_distribution(
        zone_metric_distribution)

    def _major_frequency_npp(di):
        scores = {}
        for npp_name, count in dist_npp_passage.get(di, {}).items():
            denominator = max(int(expected_slots_by_npp.get(npp_name, n_steps)), 1)
            scores[npp_name] = float(count) / denominator
        if not scores:
            return None
        highest = max(scores.values())
        return ", ".join(sorted(npp for npp, score in scores.items()
                                if abs(score - highest) <= 1e-12))

    def _major_dose_npp(di):
        scores = dist_npp_dose_max.get(di, {})
        if not scores:
            return None
        highest = max(scores.values())
        return ", ".join(sorted(npp for npp, score in scores.items()
                                if abs(score - highest) <= max(1e-15, abs(highest) * 1e-12)))

    # Complete affected-district record (not limited to the former top twenty).
    dist_freq = []
    for di in range(Mn):
        if P[di] <= 0:
            continue
        maximum = _dose(di)
        peak_record = dist_dose_date.get(di) or {}
        dist_freq.append([
            D[di]["name"], D[di]["state"], round(P[di], 6),
            _val(dist_dep_max, di), _val(dist_conc_max, di), maximum,
            round(float(average_dose[di]), 6), round(float(std_dose[di]), 6),
            peak_record.get("dose_record_utc"),
            peak_record.get("start_utc"),
            _major_frequency_npp(di), _major_dose_npp(di),
            int(Pop[di]), round(float(RI[di]), 6), district_zone(D[di]["name"])])
    dist_freq.sort(key=lambda row: (-row[2], -(row[5] or 0.0), row[0]))

    progress("start_date_analysis",
             "Analysing dose outcomes against imported accident starting dates.")
    try:
        affected_peak_records = {di: record for di, record in dist_dose_date.items()
                                 if 0 <= int(di) < len(P) and P[int(di)] > 0}
        start_date_analysis, start_date_png, start_date_summary = \
            build_accident_start_date_dose_analysis(
                saved, dose_scenarios, affected_peak_records,
                reach_events=npp_timeline_rows)
    except Exception as exc:
        start_date_analysis = []
        start_date_png = None
        start_date_summary = {"n_start_dates": 0, "n_dates_with_dose": 0,
                              "error": str(exc)}

    progress("existing_erms",
             "Evaluating coverage, detection and objective contribution of every existing ERMS.")
    performance_erms = erms
    if stored_erms_layout:
        stored_stations = list(stored_erms_layout.get("stations") or [])
        performance_erms = ((list(erms) + stored_stations)
                            if stored_erms_layout.get("lock_existing") else stored_stations)
        progress("stored_erms_performance",
                 f"Optimization skipped — evaluating {len(performance_erms)} detector(s) "
                 "from the stored layout against the imported dispersion data.")
    try:
        (existing_erms_analysis, existing_erms_png,
         existing_erms_station_total_j1_j2_png,
         existing_erms_no_redundancy_png, existing_erms_full_components_png,
         existing_erms_summary) = \
            analyse_existing_erms(
                performance_erms, D, centroids, RI, P_combined, E_combined, Pop,
                combined_scenarios, radius_km=R_c, d_min_km=D_MIN_KM,
                alpha=primary_erms_weight["alpha"],
                beta=primary_erms_weight["beta"],
                gamma=primary_erms_weight["gamma"],
                include_j3=bool(erms_include_j3))
        if stored_erms_layout:
            existing_erms_summary["performance_layout"] = "stored"
            existing_erms_summary["stored_layout_id"] = stored_erms_layout.get("id")
            existing_erms_summary["stored_layout_name"] = stored_erms_layout.get("name")
            existing_erms_summary["optimization_skipped"] = True
    except Exception as exc:
        existing_erms_analysis = []
        existing_erms_png = None
        existing_erms_station_total_j1_j2_png = None
        existing_erms_no_redundancy_png = None
        existing_erms_full_components_png = None
        existing_erms_summary = {"n_stations": len(performance_erms), "error": str(exc)}

    selected_strategy_label = ERMS_STRATEGIES.get(
        str(erms_strategy or "existing_add"), ERMS_STRATEGIES["existing_add"])
    if stored_erms_layout:
        progress("erms", "Skipping detector-location optimization; evaluating the stored "
                 "ERMS layout on the current imported scenarios.")
        opt = evaluate_stored_erms_layout(
            D, RI, centroids, combined_scenarios, erms, stored_erms_layout)
    else:
        progress("erms", f"Optimizing ERMS layout: {selected_strategy_label}.")
        opt = optimize_erms_strategy(
            D, RI, centroids, combined_scenarios, erms,
            strategy=str(erms_strategy or "existing_add"),
            j_target=float(j_target), max_new=int(max_new_erms),
            R_c=R_c, d_min=D_MIN_KM,
            alpha=primary_erms_weight["alpha"],
            beta=primary_erms_weight["beta"],
            gamma=primary_erms_weight["gamma"],
            eligible=eligible_combined, min_marginal_gain=0.005,
            include_j3=bool(erms_include_j3))
    opt["n_sources"] = n_risk_sources
    opt["n_scenarios"] = len(combined_scenarios)
    suggested = opt["selected"]
    for station in suggested:
        di = station["di"]
        station["frequency"] = round(P_combined[di], 6)
        station["max_dose"] = (round(E_combined[di], 6)
                               if E_combined[di] > 0 else None)
        station["population"] = int(Pop[di])
        station["risk_index"] = round(RI[di], 6)
    objective_png = plot_erms_objective_trace(opt)
    if stored_erms_layout:
        progress("erms_robustness", "Weight-combination optimization skipped for stored-layout mode.")
        erms_robustness = {
            "rows": [], "site_stability": [], "robust_core_sites": [],
            "consensus_suggestions": [], "n_weight_sets": 0,
            "include_j3": bool(erms_include_j3), "skipped": True,
            "skip_reason": "stored ERMS layout selected"}
        erms_robustness_png = None
    else:
        progress("erms_robustness",
                 f"Testing ERMS robustness across {len(normalized_erms_weights)} weight set(s).")
        erms_robustness = analyse_erms_weight_robustness(
            D, RI, centroids, combined_scenarios, erms,
            normalized_erms_weights, include_j3=bool(erms_include_j3),
            strategy=str(erms_strategy or "existing_add"),
            j_target=float(j_target), max_new=int(max_new_erms),
            R_c=R_c, d_min=D_MIN_KM, eligible=eligible_combined,
            min_marginal_gain=0.005, primary_opt=opt)
        erms_robustness_png = erms_robustness.pop("png", None)

    progress("district_maps", "Rendering six district indicator maps, including dose SD.")
    district_metric_pngs = {}
    metric_specs = [
        ("frequency", P, "District plume-passage frequency", "Frequency (0–1)", "YlGnBu", False),
        ("maximum_dose", E, "Maximum cumulative effective dose by district",
         "Maximum dose (mSv)", "YlOrRd", True),
        ("average_dose", average_dose, "Average cumulative effective dose by district",
         "Average dose per dose-enabled scenario (mSv)", "YlOrRd", True),
        ("dose_std", std_dose, "Cumulative effective-dose variability by district",
         "Standard deviation across dose-enabled scenarios (mSv)", "YlOrRd", True),
        ("population", Pop, "District population", "Population", "PuBuGn", True),
        ("risk_index", RI, "District risk index", "Risk index (0–1)", "OrRd", False),
    ]
    for key, values, title, label, cmap, log_scale in metric_specs:
        try:
            district_metric_pngs[key] = DIST.plot_district_metric(
                D, {i: values[i] for i in range(Mn)}, title, label,
                cmap=cmap, log_scale=log_scale)
        except Exception as exc:
            print(f"district metric map {key} failed: {exc}")
            district_metric_pngs[key] = None
    progress("district_maps", "Six district indicator maps complete.", status="complete")

    # per-district risk table (RI = risk index)
    vuln = []
    coverage_reference_erms = performance_erms if stored_erms_layout else erms
    for i in range(Mn):
        if not eligible_source[i]:
            continue
        cy, cx = centroids[i]
        ner = min((RD.haversine_km(cy, cx, e["lat"], e["lon"])
                   for e in coverage_reference_erms), default=None) if coverage_reference_erms else None
        nearest = min(coverage_reference_erms,
                      key=lambda e: RD.haversine_km(cy, cx, e["lat"], e["lon"])) \
            if coverage_reference_erms else None
        vuln.append({"di": i, "name": D[i]["name"], "state": D[i]["state"],
                     "lat": round(cy, 4), "lon": round(cx, 4),
                     "freq": round(P[i], 3), "max_dose": (round(E[i], 6) if E[i] > 0 else None),
                     "freq_norm": round(Pn[i], 6), "dose_norm": round(En[i], 6),
                     "population_norm": round(Popn[i], 6),
                     "combined_freq_norm": round(Pn_combined[i], 6),
                     "combined_dose_norm": round(En_combined[i], 6),
                     "source_risk": round(RI_source[i], 6),
                     "population": int(Pop[i]),
                     "nearest_erms": (nearest["name"] if nearest else None),
                     "nearest_km": (round(ner, 1) if ner is not None else None),
                     "covered": bool(ner is not None and ner <= R_c),
                     "vulnerability": round(RI[i], 4)})
    vuln.sort(key=lambda v: -v["vulnerability"])
    locked_map_erms = erms if opt.get("n_locked_existing", 0) else []
    district_risk_weights = {"frequency": w_p, "dose": w_d,
                             "population": w_pop}
    vmap_png = (DIST.plot_vulnerability_map(
        D, vuln, locked_map_erms, suggested, R_c, (src_lat, src_lon), name,
        risk_weights=district_risk_weights) if D else None)
    if not stored_erms_layout:
        progress("erms_robustness_maps",
                 f"Rendering ERMS coverage-gap maps for {len(erms_robustness.get('rows') or [])} "
                 "weight combination(s) and the final consensus layout.")
    erms_weight_map_pngs = []
    for config in erms_robustness.get("rows") or []:
        try:
            config_png = DIST.plot_vulnerability_map(
                D, vuln, locked_map_erms, config.get("selected_details") or [],
                float(config.get("coverage_radius_km") or R_c),
                (src_lat, src_lon), f"{name} · {config.get('name') or 'weight set'}",
                risk_weights=district_risk_weights) if D else None
        except Exception as exc:
            print(f"ERMS robustness coverage map failed for {config.get('name')}: {exc}")
            config_png = None
        erms_weight_map_pngs.append({
            "no": config.get("no"), "name": config.get("name"),
            "coverage_radius_km": config.get("coverage_radius_km"),
            "png": config_png})
    consensus_sites_for_map = [{
        "name": row.get("site"), "state": row.get("state"),
        "lat": row.get("lat"), "lon": row.get("lon")}
        for row in erms_robustness.get("consensus_suggestions") or []]
    consensus_radius_km = float(
        erms_robustness.get("consensus_coverage_radius_km") or R_c)
    # The star remains the objective-evaluated district centroid. The coloured
    # 100 km envelope communicates a practical candidate siting region only.
    consensus_candidate_area_radius_km = 100.0
    erms_robustness["consensus_candidate_area_radius_km"] = (
        consensus_candidate_area_radius_km)
    try:
        erms_consensus_map_png = (DIST.plot_vulnerability_map(
            D, vuln, locked_map_erms, consensus_sites_for_map,
            consensus_radius_km, (src_lat, src_lon),
            f"{name} · final weight-consensus",
            suggestion_area_radius_km=consensus_candidate_area_radius_km,
            risk_weights=district_risk_weights)
            if D and not stored_erms_layout else None)
    except Exception as exc:
        print(f"ERMS consensus coverage map failed: {exc}")
        erms_consensus_map_png = None
    _mark_stage("district_risk_and_figures")
    # ---- weather <-> dispersion correlation across the ensemble ----
    progress("correlation", "Computing weather–dispersion relationships.")
    try:
        corr = weather_dispersion_correlation(records)
    except Exception as _e:
        corr = {"ok": False, "error": str(_e)}
    weather_relation = None
    if relate_weather:
        try:
            launch_stability = {}
            for scenario in relation_outcomes:
                parts = str(scenario).split("|")
                source_key = parts[0] if len(parts) >= 3 else _npp_key(name)
                stamp_value = parts[-1]
                try:
                    launch = dt.datetime.strptime(stamp_value, "%Y-%m-%d %H:%M")
                except ValueError:
                    continue
                values = (exact_weather_by_npp.get(source_key, {}) or {}).get(launch)
                if values:
                    launch_stability[scenario] = values
            weather_relation = build_weather_relation(
                relation_samples, relation_outcomes, "dispersion", country,
                launch_stability=launch_stability)
        except Exception as _e:
            weather_relation = {"ok": False, "error": str(_e),
                                "kind": "dispersion", "country": country}
    _mark_stage("weather_correlation")
    performance_info["stage_seconds"] = dict(_stage_seconds)
    performance_info["total_seconds"] = round(time.perf_counter() - _multi_started, 3)
    performance_info["district_cache_points"] = len(district_point_cache)
    performance_info["files_processed"] = n_runs
    _MULTI_CACHE["last"] = {"lats": lats, "lons": lons, "freq": fr_vals,
                            "dist_freq": dist_freq, "timeline": timeline,
                            "coverage_timeline": coverage_timeline,
                            "files": (files if len(files) <= 500 else []),
                            "files_count": len(files),
                            "timeline_png": tl_png,
                            "coverage_area_km2": union_coverage["area_km2"],
                            "mean_scenario_area_km2": mean_scenario_area,
                            "std_scenario_area_km2": std_scenario_area,
                            "max_scenario_area_km2": max_scenario_area,
                            "vuln": vuln, "suggested": suggested, "risk_opt": opt,
                            "stored_erms_reuse": ({
                                "enabled": True, "id": stored_erms_layout.get("id"),
                                "name": stored_erms_layout.get("name"),
                                "optimization_skipped": True,
                                "performance_station_count": len(performance_erms)}
                                if stored_erms_layout else {"enabled": False}),
                            "objective_png": objective_png,
                            "erms_robustness": erms_robustness,
                            "erms_robustness_png": erms_robustness_png,
                            "erms_weight_map_pngs": erms_weight_map_pngs,
                            "erms_consensus_map_png": erms_consensus_map_png,
                            "district_metric_pngs": district_metric_pngs,
                            "start_date_analysis": start_date_analysis,
                            "start_date_summary": start_date_summary,
                            "start_date_png": start_date_png,
                            "existing_erms_analysis": existing_erms_analysis,
                            "existing_erms_summary": existing_erms_summary,
                            "existing_erms_png": existing_erms_png,
                            "existing_erms_station_total_j1_j2_png": existing_erms_station_total_j1_j2_png,
                            "existing_erms_no_redundancy_png": existing_erms_no_redundancy_png,
                            "existing_erms_full_components_png": existing_erms_full_components_png,
                            "zone_analysis": zone_analysis, "zone_png": zone_png,
                            "top_district_rankings": top_district_rankings,
                            "top_district_png": top_district_png,
                            "zone_metric_distribution": zone_metric_distribution,
                            "zone_metric_distribution_png": zone_metric_distribution_png,
                            "performance": performance_info,
                            "n_risk_sources": n_risk_sources,
                            "district_risk_weights": {
                                "frequency": w_p, "dose": w_d,
                                "population": w_pop,
                                "sum": w_p + w_d + w_pop},
                            "risk_sources": [s["name"] for s in source_results],
                            "npp_comparison": npp_comparison,
                            "npp_comparison_png": npp_comparison_png,
                            "npp_timeline": npp_timeline_rows,
                            "corr": corr, "records": records,
                            "event_district_records": event_district_records,
                            "weather_relation": weather_relation,
                            "distance_analysis": distance_analysis,
                            "district_distance": district_distance,
                            "distance_png": distance_png,
                            "import_data": {"enabled": bool(import_data),
                                            "folder": import_root,
                                            "folders": import_roots,
                                            "matched": n_runs,
                                            "missing": max(expected_archive_slots - n_runs, 0),
                                            "min_file_size_kb": min_import_file_kb,
                                            "filtered_small_files": len(filtered_small_cdump_files),
                                            "filtered_examples": filtered_small_cdump_files[:20]},
                            "focus_traj": {"enabled": bool(focus_traj),
                                           "screened": n_steps - len(focus_trajectory_errors),
                                           "selected": sum(row.get("status") in ("REACH", "PROBABLE", "REUSED")
                                                           for row in focus_records),
                                           "rejected": len(focus_rejected),
                                           "trajectory_errors": len(focus_trajectory_errors),
                                           "reused_existing": len(reused_dates),
                                           "generated": len(generated_dates),
                                           "buffer_km": float(focus_buffer_km),
                                           "angle_buffer_deg": 20.0,
                                           "file": focus_file},
                            "txt_archive": {"enabled": bool(archive_txt),
                                            "folder": archive_root,
                                            "files": archive_files,
                                            "errors": archive_errors},
                            "dose_scenarios": dose_scenarios,
                            "rate_scenarios": rate_scenarios,
                            "src": (src_lat, src_lon), "tgt": tgt,
                            "name": name, "country": country,
                            "tag": f"{safe}_{start_stamp}_{end_stamp}"}
    progress("complete",
             f"All processing complete: {n_runs} dispersion file(s), {n_reach} reaching {country}.",
             status="complete", current=n_steps, total=n_steps, done=True)
    return {"ok": True, "n_runs": n_runs, "n_reach": n_reach, "errors": errors,
            "reach_activity_setting": reach_setting,
            "frequency_denominator": frequency_denominator,
            "n_planned_dates": n_steps,
            "dose_runs": dose_runs, "dose_errors": dose_errors,
            "n_risk_sources": n_risk_sources,
            "district_risk_weights": {
                "frequency": w_p, "dose": w_d,
                "population": w_pop,
                "sum": w_p + w_d + w_pop},
            "risk_sources": [s["name"] for s in source_results],
            "npp_comparison": npp_comparison,
            "dose_scenarios": [{k: v for k, v in row.items() if k != "path"}
                               for row in dose_scenarios],
            "rate_scenarios": [{k: v for k, v in row.items() if k != "path"}
                                for row in rate_scenarios],
            "rate_districts": [{"id": index, "name": district["name"],
                                "state": district["state"]}
                               for index, district in enumerate(D)] if rate_scenarios else [],
            "npp_comparison_fig": ("data:image/png;base64," +
                base64.b64encode(npp_comparison_png).decode()
                if npp_comparison_png else None),
            "reach_freq": round(freq, 4), "n_cells": len(hit),
            "coverage_area_km2": round(union_coverage["area_km2"], 1),
            "mean_scenario_area_km2": round(mean_scenario_area, 1),
            "std_scenario_area_km2": round(std_scenario_area, 1),
            "max_scenario_area_km2": round(max_scenario_area, 1),
            "coverage_threshold_pct": round(float(thr_frac) * 100.0, 4),
            "dist_freq": dist_freq,
            "files": (files if len(files) <= 500 else []),
            "files_count": len(files), "files_truncated": len(files) > 500,
            "zone_analysis": zone_analysis,
            "top_district_rankings": top_district_rankings,
            "zone_metric_distribution": zone_metric_distribution,
            "top_district_fig": ("data:image/png;base64," +
                base64.b64encode(top_district_png).decode()
                if top_district_png else None),
            "zone_metric_distribution_fig": ("data:image/png;base64," +
                base64.b64encode(zone_metric_distribution_png).decode()
                if zone_metric_distribution_png else None),
            "performance": performance_info,
            "zone_fig": ("data:image/png;base64," + base64.b64encode(zone_png).decode()
                         if zone_png else None),
            "district_metric_figs": {
                key: ("data:image/png;base64," + base64.b64encode(png).decode()
                      if png else None)
                for key, png in district_metric_pngs.items()},
            "start_date_analysis": start_date_analysis,
            "start_date_summary": start_date_summary,
            "start_date_fig": ("data:image/png;base64," +
                               base64.b64encode(start_date_png).decode()
                               if start_date_png else None),
            "existing_erms_analysis": existing_erms_analysis,
            "existing_erms_summary": existing_erms_summary,
            "existing_erms_fig": ("data:image/png;base64," +
                                  base64.b64encode(existing_erms_png).decode()
                                  if existing_erms_png else None),
            "existing_erms_station_total_j1_j2_fig": ("data:image/png;base64," +
                base64.b64encode(existing_erms_station_total_j1_j2_png).decode()
                if existing_erms_station_total_j1_j2_png else None),
            "existing_erms_no_redundancy_fig": ("data:image/png;base64," +
                base64.b64encode(existing_erms_no_redundancy_png).decode()
                if existing_erms_no_redundancy_png else None),
            "existing_erms_full_components_fig": ("data:image/png;base64," +
                base64.b64encode(existing_erms_full_components_png).decode()
                if existing_erms_full_components_png else None),
            "n_erms": len(performance_erms), "vuln": vuln, "suggested": suggested,
            "risk_opt": opt, "corr": corr,
            "stored_erms_reuse": ({
                "enabled": True, "id": stored_erms_layout.get("id"),
                "name": stored_erms_layout.get("name"),
                "optimization_skipped": True,
                "performance_station_count": len(performance_erms),
                "coverage_radius_km": R_c,
                "weights": {"alpha": primary_erms_weight["alpha"],
                            "beta": primary_erms_weight["beta"],
                            "gamma": primary_erms_weight["gamma"]}}
                if stored_erms_layout else {"enabled": False}),
            "import_data": {"enabled": bool(import_data),
                            "folder": import_root,
                            "folders": import_roots,
                            "matched": n_runs,
                            "missing": max(expected_archive_slots - n_runs, 0),
                            "min_file_size_kb": min_import_file_kb,
                            "filtered_small_files": len(filtered_small_cdump_files),
                            "filtered_examples": filtered_small_cdump_files[:20]},
            "focus_traj": {"enabled": bool(focus_traj),
                           "screened": n_steps - len(focus_trajectory_errors),
                           "selected": sum(row.get("status") in ("REACH", "PROBABLE", "REUSED")
                                           for row in focus_records),
                           "rejected": len(focus_rejected),
                           "trajectory_errors": len(focus_trajectory_errors),
                           "reused_existing": len(reused_dates),
                           "generated": len(generated_dates),
                           "buffer_km": float(focus_buffer_km),
                           "angle_buffer_deg": 20.0,
                           "file": focus_file},
            "txt_archive": {"enabled": bool(archive_txt),
                            "folder": archive_root,
                            "files": archive_files,
                            "errors": archive_errors},
            "objective_fig": "data:image/png;base64," + base64.b64encode(objective_png).decode(),
            "erms_robustness": erms_robustness,
            "erms_robustness_fig": ("data:image/png;base64," +
                base64.b64encode(erms_robustness_png).decode()
                if erms_robustness_png else None),
            "erms_weight_map_figs": [{
                "no": row.get("no"), "name": row.get("name"),
                "coverage_radius_km": row.get("coverage_radius_km"),
                "fig": ("data:image/png;base64," + base64.b64encode(row["png"]).decode()
                        if row.get("png") else None)}
                for row in erms_weight_map_pngs],
            "erms_consensus_map_fig": ("data:image/png;base64," +
                base64.b64encode(erms_consensus_map_png).decode()
                if erms_consensus_map_png else None),
            "weather_relation": weather_relation,
            "distance_analysis": distance_analysis,
            "district_distance": district_distance,
            "distance_fig": ("data:image/png;base64," + base64.b64encode(distance_png).decode()
                             if distance_png else None),
            "freq_fig": "data:image/png;base64," + base64.b64encode(freq_png).decode(),
            "timeline_fig": "data:image/png;base64," + base64.b64encode(tl_png).decode(),
            "area_date_fig": ("data:image/png;base64," + base64.b64encode(area_png).decode()
                              if area_png else None),
            "vuln_fig": ("data:image/png;base64," + base64.b64encode(vmap_png).decode()
                         if vmap_png else None)}

def run_eulerian(lat, lon, name, country, start_ymd, hour, days, source="ERA5",
                 half_life_h=192.0, K=5000.0, v_dep=0.005, span_deg=None,
                 source_env=None, allow_spatial_era5=True):
    """Eulerian (fixed-grid) advection-diffusion dispersion driven by ERA5 wind. Reads a
    spatially-varying 10 m wind field at the release time (falls back to the mean wind),
    solves the 2-D advection-diffusion equation on a lat-lon grid, and returns the column
    concentration footprint in the same visual style as the Gaussian plot, plus a plain
    explanation of the method. Independent of the Gaussian/HYSPLIT paths."""
    import datetime as dt
    tgt = CAPITALS.get(country, MALAYSIA_TARGET)
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return {"error": "Start date must be YYYYMMDD."}
    mylist, si, ei = months_in_range(start_ymd, days)
    env = source_env
    if env is None:
        with _LOCK:
            env = sample_source_env(mylist, si, ei, lat, lon)
    if not env:
        return {"error": "No ERA5 weather data at this source/period."}
    dist = RD.haversine_km(lat, lon, tgt[0], tgt[1])
    bearing = RD.bearing_deg(lat, lon, tgt[0], tgt[1])
    align = RD.ang_diff(env["to_dir"], bearing)
    H_mix = env.get("mean_blh") or 1000.0
    if span_deg is None:
        span_deg = max(20.0, min(60.0, dist / 90.0 + 12.0))
    # Try to read a spatially-varying ERA5 10 m wind field at the release time.
    # For GDAS/NCEP ensemble runs the wind comes from the same HYSPLIT met source
    # via source_env, so do not silently overlay ERA5 spatial winds.
    Ugrid = Vgrid = glats = glons = None
    if allow_spatial_era5:
        try:
            path = find_2d(MONTHS[s_dt.month - 1], s_dt.year)
            if path:
                with _LOCK:
                    gl, go, _f, U, V = read_map_fields(path, "10u",
                                                       int(s_dt.strftime("%Y%m%d")), s_dt.hour * 100)
                if U is not None and V is not None:
                    Ugrid, Vgrid, glats, glons = U, V, gl, go
        except Exception:
            pass
    run_hours = max(6, int(days) * 24)
    LON, LAT, C, Ug, Vg, meta = RD.eulerian_advdiff_grid(
        lat, lon, env["mean_u"], env["mean_v"], run_hours=run_hours, span_deg=span_deg,
        K=float(K), half_life_h=float(half_life_h), H_mix=H_mix, v_dep=float(v_dep), Q=1e12,
        Ugrid=Ugrid, Vgrid=Vgrid, glats=glats, glons=glons)
    cmax = meta["cmax"]
    ct = grid_receptor_activity(LON, LAT, C, country, tgt)
    reaches, reach_ratio, reach_setting = dispersion_reach_decision(ct, cmax)
    coverage = RD.plume_coverage_area_km2(LAT, LON, C, threshold_frac=1e-3)
    png = RD.plot_eulerian(LON, LAT, C, Ug, Vg, (lat, lon), tgt, name, country,
                           conc_at_target=ct, reaches=reaches, meta=meta)
    img = "data:image/png;base64," + base64.b64encode(png).decode()
    lam_d = math.log(2.0) / half_life_h * 24.0
    explain = [
        {"title": "1. What an Eulerian model is",
         "text": ("Unlike the Gaussian plume (an analytic formula) or HYSPLIT (Lagrangian "
         "particles that are tracked one by one), the <b>Eulerian</b> view fixes a grid in "
         "space and solves for the pollutant <b>concentration in every cell</b> as it changes "
         "in time. The governing equation is the <b>advection-diffusion</b> balance "
         "∂C/∂t + u·∂C/∂x + v·∂C/∂y = K(∂²C/∂x² + ∂²C/∂y²) + S − (λ + v<sub>d</sub>/H)·C, "
         "where <i>u,v</i> is the wind, <i>K</i> the turbulent diffusivity, <i>S</i> the "
         "release, <i>λ</i> radioactive decay and <i>v<sub>d</sub>/H</i> dry deposition.")},
        {"title": "2. How ERA5 drives it",
         "text": (f"The wind that advects the plume comes from ERA5: {meta['wind']}. "
         + (f"At the release time the full 10 m wind field over the domain is read and "
            "bilinearly interpolated onto the computational grid, so the plume can curve as "
            "the real wind curves." if meta['wind'].startswith('ERA5 spa') else
            f"Here the domain mean wind ({env['speed']:.1f} m/s toward {env['to_dir']:.0f}°) "
            "is used uniformly because the instantaneous field was unavailable.")
         + f" Mixing depth H = {H_mix:.0f} m and the diffusivity K = {meta['K']:.0f} m²/s "
           "come from the boundary-layer state.")},
        {"title": "3. How it is solved",
         "text": (f"The equation is stepped explicitly in time on a <b>{meta['grid_n']}×"
         f"{meta['grid_n']}</b> grid ({meta['dx_km']} km cells). Advection uses a first-order "
         f"<b>upwind</b> scheme (stable in the wind direction), diffusion a central second "
         f"difference. The step Δt = {meta['dt_h']} h is set by the <b>CFL</b> limit and the "
         f"run integrates <b>{meta['n_steps']} steps</b> over {run_hours} h. A continuous "
         f"source sits at the plant cell; each step applies decay (half-life {half_life_h:.0f} h "
         f"≈ {lam_d:.3f}/day) and a v<sub>d</sub>={v_dep} m/s deposition sink; the domain edges "
         "are open (outflow).")},
        {"title": "4. Result",
         "text": (f"The straight-line bearing to <b>{country}</b> is {bearing:.0f}° at "
         f"{dist:.0f} km; the transport wind points {align:.0f}° away from it. The modelled "
         "column concentration at the receptor is "
         f"<b>{100.0 * reach_ratio:.2g}% of the domain maximum</b> — "
         + ("<b>the plume reaches the receptor</b>." if reaches else
            "<b>the plume misses the receptor</b> for this release time.")
         + f" The plume covers <b>{coverage['area_km2']:,.1f} km²</b> at or above "
           "0.1% of its peak. The footprint is drawn below, with the ERA5 wind field "
           "overlaid as grey arrows.")},
    ]
    return {"ok": True, "engine": "eulerian", "name": name, "country": country,
            "fig": img, "reaches": bool(reaches),
            "receptor_activity": ct, "reach_activity_setting": reach_setting,
            "reach_pct": round(100.0 * reach_ratio, 3), "meta": meta,
            "coverage_area_km2": round(coverage["area_km2"], 1),
            "coverage_cells": coverage["n_cells"], "coverage_threshold_pct": 0.1,
            "dist_km": round(dist, 0), "bearing": round(bearing, 0), "align": round(align, 0),
            "speed": round(env["speed"], 2), "blh": round(H_mix, 0), "explain": explain}


def full_simulation(lat, lon, name, country, start_ymd, hour, days, source="ERA5", nuclides=None,
                    numpar=2500, maxpar=500000, part_output=False, make_kmz=False):
    """Run the whole chain for ONE source coordinate and return an ordered list of
    explained stages: weather input -> local wind climate -> transport ->
    dispersion -> synthesis of the driving factors."""
    import datetime as dt
    print(f"[FULLSIM] start: {name} {start_ymd} {int(hour):02d}Z  {days}d  src={source}",
          flush=True)
    tgt = CAPITALS.get(country, MALAYSIA_TARGET)
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return {"error": "Start date must be YYYYMMDD."}
    # Dashboard values are authoritative: validate, persist to the batch file,
    # then clean products from the previous run before HYSPLIT starts.
    try:
        with _LOCK:
            particle_cfg = update_dose_batch_particle_settings(numpar, maxpar)
            cleanup_before = cleanup_hysplit_transients()
    except (OSError, ValueError, RuntimeError) as exc:
        return {"error": f"Particle settings were not saved: {exc}"}
    numpar = particle_cfg["numpar"]
    maxpar = particle_cfg["maxpar"]
    print(f"[FULLSIM] particles saved to {particle_cfg['source']}: "
          f"NUMPAR={numpar}, MAXPAR={maxpar}", flush=True)
    mylist, si, ei = months_in_range(start_ymd, days)
    with _LOCK:
        env = sample_source_env(mylist, si, ei, lat, lon)
    if not env:
        return {"error": "No ERA5 weather data at this source/period."}

    dist = RD.haversine_km(lat, lon, tgt[0], tgt[1])
    bearing = RD.bearing_deg(lat, lon, tgt[0], tgt[1])
    align = RD.ang_diff(env["to_dir"], bearing)
    speed = env["speed"]
    travel_h = (dist / (speed * 3.6)) if speed > 0.1 else None
    heads_toward = align <= (env["dir_std"] + 22.5)
    # radioactive decay reference (I-131, 8.02 d) over travel time
    if travel_h is not None:
        rem_i131 = 0.5 ** (travel_h / (8.02 * 24))
        rem_cs137 = 0.5 ** (travel_h / (30.17 * 365 * 24))
    else:
        rem_i131 = rem_cs137 = None

    stages = []

    # --- Stage 1: weather input field ---
    img1 = None
    try:
        stamps = enumerate_map_times(start_ymd, hour, 1)
        if stamps:
            d0, t0 = stamps[0]
            png = render_map_at("msl", d0, t0)
            if png:
                img1 = "data:image/png;base64," + base64.b64encode(png).decode()
    except Exception:
        pass
    stages.append({"title": "1. Weather input (ERA5 reanalysis)",
        "text": ("The simulation begins with gridded ERA5 reanalysis fields over the "
        "region: 10 m wind components (u, v), mean sea-level pressure, boundary-layer "
        "(mixing) height, and precipitation. These fields define the atmospheric state "
        "that will transport and disperse any release from <b>" + name + "</b> "
        f"({lat:.2f}°, {lon:.2f}°). The pressure pattern below sets up the "
        "wind: air flows from high to low pressure, deflected by the Coriolis force, so "
        "the isobars and wind vectors explain the prevailing transport direction."),
        "img": img1})

    # Complete source-weather summary over the selected simulation period.  This
    # exposes the actual inputs rather than only describing them in prose.
    def _summary(v, unit="", nd=1):
        return (f"{v:.{nd}f}{unit}" if isinstance(v, (int, float)) and np.isfinite(v)
                else "n/a")
    weather_img = None
    try:
        if env.get("series"):
            weather_img = "data:image/png;base64," + base64.b64encode(
                RD.plot_fullsim_weather_timeseries(
                    env["series"], title=f"Source weather — {name}")).decode()
    except Exception as _e:
        print("full-simulation weather plot failed:", _e)
    weather_table = {"headers": ["Weather variable", "Period value", "Role in dispersion"],
        "rows": [
            ["10 m wind speed", f"mean {_summary(env.get('mean_wind_speed'), ' m/s')}; max {_summary(env.get('max_wind_speed'), ' m/s')}",
             "advection speed, travel time and downwind dilution"],
            ["Mean wind vector (u, v)", f"({_summary(env.get('mean_u'), '', 2)}, {_summary(env.get('mean_v'), '', 2)}) m/s",
             "sets the prevailing transport direction"],
            ["ERA5 friction velocity u*", f"mean {_summary(env.get('mean_ustar'), ' m/s', 3)}; max {_summary(env.get('max_ustar'), ' m/s', 3)}",
             "direct surface-layer measure of mechanical turbulence"],
            ["Boundary-layer height", f"mean {_summary(env.get('mean_blh'), ' m', 0)}; range {_summary(env.get('min_blh'), '', 0)}–{_summary(env.get('max_blh'), ' m', 0)}",
             "vertical depth available for plume mixing"],
            ["2 m air temperature", f"mean {_summary(env.get('mean_temp_c'), ' °C')}; range {_summary(env.get('min_temp_c'), '', 1)}–{_summary(env.get('max_temp_c'), ' °C')}",
             "surface heating drives convective turbulence and stability"],
            ["Surface pressure", _summary(env.get("mean_sp_hpa"), " hPa"),
             "near-surface density and pressure state at the source"],
            ["Mean sea-level pressure", _summary(env.get("mean_msl_hpa"), " hPa"),
             "synoptic pressure pattern driving the regional wind"],
            ["Total precipitation", _summary(env.get("total_precip"), " mm"),
             "wet scavenging and surface deposition"],
            ["Terrain elevation", _summary(env.get("terrain_m"), " m", 0),
             "surface exposure, flow steering and mechanical mixing"],
        ]}
    stages.append({"title": "Source weather variables over the simulation period",
        "text": ("These are the actual nearest-grid-point ERA5 inputs sampled at the source "
                 "for the selected period. The first panel explicitly plots <b>friction velocity "
                 "u*</b>, the ERA5 surface-layer turbulence value; the remaining panels show the "
                 "wind, mixing depth, temperature, pressure and precipitation that control plume "
                 "transport, dilution, stability and removal."),
        "img": weather_img, "table": weather_table})

    # --- Stage 2: local wind climate at the source ---
    img2 = None
    try:
        loc = [{"name": name, "lat": lat, "lon": lon, "elev": 10.0}]
        with _LOCK:
            times, series = extract_points_multi(mylist, loc, "wdir", si, ei)
        if times:
            png = render_windrose(times, series, loc)
            img2 = "data:image/png;base64," + base64.b64encode(png).decode()
    except Exception:
        pass
    stages.append({"title": "2. Local wind climate at the source",
        "text": (f"Over the period, the mean 10 m wind is <b>{speed:.1f} m/s</b>, blowing "
        f"<b>from the {_compass16(env['from_dir'])}</b> toward the "
        f"<b>{_compass16(env['to_dir'])}</b> ({env['to_dir']:.0f}°). The directional "
        f"variability (circular std) is <b>{env['dir_std']:.0f}°</b> — "
        + ("a steady, well-defined flow, so the plume stays narrow and directed."
           if env['dir_std'] < 25 else
           "a variable flow, so the plume fans out over a wider arc.") +
        " The wind rose shows the full distribution of directions and speeds."),
        "img": img2})

    # stability / turbulence: ERA5 3-D profile -> Bulk Richardson + lapse rate
    st_cls, st_label, st_conv, st_dn = estimate_stability(speed, env["mean_blh"], int(hour), lon)
    import datetime as _dts
    _sd0 = _dts.datetime.strptime(str(start_ymd), "%Y%m%d")
    prof3d = None
    try:
        prof3d = source_profile_3d(MONTHS[_sd0.month - 1], _sd0.year, _sd0.day, int(hour), lat, lon)
    except Exception:
        prof3d = None
    rb, rb_cls = bulk_richardson(prof3d) if prof3d else (None, "n/a")
    elr, elr_cls = env_lapse_rate(prof3d) if prof3d else (None, "n/a")

    # --- Stage: vertical structure, wind shear & lapse rate (ERA5 3-D + profile.exe) ---
    prof_img = None; prof_table = None
    if prof3d:
        try:
            cols3 = ["PRES", "HGTS", "TEMP", "TPOT", "UWND", "VWND", "RELH"]
            prof_img = "data:image/png;base64," + base64.b64encode(
                RD.plot_profile(prof3d, cols3)).decode()
            rows = [[f"{lv.get(c, float('nan')):.1f}" for c in cols3] for lv in prof3d[:10]]
            prof_table = {"headers": cols3, "rows": rows}
        except Exception:
            pass
    # profile.exe (Windows) as an independent check
    prof_exe = run_profile_tool(lat, lon, start_ymd, hour, source)
    exe_note = (" profile.exe also produced a sounding (raw below) as an independent check."
                if prof_exe.get("ok") else
                " <i>profile.exe (Windows) will add its own sounding here when run.</i>")
    elr_txt = (f"The <b>environmental lapse rate</b> over the lowest ~1.5 km is "
               f"<b>{elr:.1f} K/km</b> (dry-adiabatic = 9.8 K/km) &rarr; <b>{elr_cls}</b>. "
               if elr is not None else "")
    stages.append({"title": "Vertical structure, wind shear & lapse rate",
        "text": ("The vertical profile at the source (from the ERA5 3-D fields) shows how "
        "wind and temperature change with height. <b>Wind shear</b> generates "
        "<b>mechanical turbulence</b>; the <b>temperature/potential-temperature lapse</b> "
        "sets <b>static stability</b> — potential temperature rising with height means a "
        "stable layer that suppresses vertical mixing, while a well-mixed (constant-θ) or "
        "decreasing profile means convective, unstable conditions. " + elr_txt + exe_note),
        "img": prof_img, "table": prof_table,
        "raw": (prof_exe.get("raw") if prof_exe.get("ok") else None)})

    # --- Stage: turbulence & stability by three methods (Rb, lapse rate, vmixing) ---
    vmix = run_vmixing_tool(lat, lon, start_ymd, hour, source,
                            run_hours=int(min(int(days) * 24, 120)))
    stab_rows = vmix.get("stability") or []
    sim_dt = _dts.datetime(_sd0.year, _sd0.month, _sd0.day, int(hour))
    sr = min(stab_rows, key=lambda r: abs((r["dt"] - sim_dt).total_seconds())) if stab_rows else None
    vmix_psq = sr["psq"] if sr else None
    vmix_ustar = sr.get("ustar") if sr else None
    kz_v = (sr.get("kz10") / 10.0) if (sr and sr.get("kz10") is not None) else None
    # stairs comparison over time (vmixing PSQ vs Rb vs lapse rate)
    stairs_img = None
    try:
        cmp_rows = [r for r in stab_rows
                    if sim_dt <= r["dt"] <= sim_dt + _dts.timedelta(days=int(days) + 1)]
        cmp_rows = (cmp_rows or stab_rows)[:16]
        if cmp_rows:
            tset = {(int(r["dt"].strftime("%Y%m%d")), r["dt"].hour * 100) for r in cmp_rows}
            profs = source_profiles_multi(MONTHS[_sd0.month - 1], _sd0.year, lat, lon, tset)
            tl = []; psq_s = []; rb_s = []; el_s = []
            for r in cmp_rows:
                k = (int(r["dt"].strftime("%Y%m%d")), r["dt"].hour * 100)
                lv = profs.get(k)
                rb_s.append(_rb_index(bulk_richardson(lv)[0]) if lv else None)
                el_s.append(_elr_index(env_lapse_rate(lv)[0]) if lv else None)
                psq_s.append(PSQ_INDEX.get(r["psq"]))
                tl.append(r["dt"].strftime("%m-%d %Hh"))
            if any(v is not None for v in psq_s + rb_s + el_s):
                stairs_img = "data:image/png;base64," + base64.b64encode(
                    RD.plot_stability_stairs(tl, {"vmixing (Pasquill)": psq_s,
                        "Bulk Richardson": rb_s, "Environmental lapse rate": el_s})).decode()
    except Exception as _e:
        print("stairs plot failed:", _e)
    blh_s = (f"{env['mean_blh']:.0f} m" if env["mean_blh"] is not None else "n/a")
    method_table = {"headers": ["Method", "Computed value (sim time)", "Stability class"], "rows": [
        ["ERA5 friction velocity u* (period)",
         (f"mean {env['mean_ustar']:.3f} m/s; max {env['max_ustar']:.3f} m/s"
          if env.get("mean_ustar") is not None and env.get("max_ustar") is not None else "n/a"),
         "mechanical turbulence magnitude"],
        ["vmixing friction velocity u* (sim time)",
         (f"u* = {vmix_ustar:.3f} m/s" if vmix_ustar is not None else "n/a"),
         "HYSPLIT surface-layer turbulence"],
        ["vmixing vertical eddy diffusivity Kz", 
         (f"Kz = {kz_v:.1f} m²/s" if kz_v is not None else "n/a"),
         "vertical turbulent mixing strength"],
        ["Bulk Richardson number (Rb)",
         (f"Rb = {rb:.2f}" if rb is not None else "n/a"), rb_cls],
        ["Environmental lapse rate",
         (f"{elr:.1f} K/km" if elr is not None else "n/a"), elr_cls],
        ["vmixing STABILITY.txt (Pasquill)",
         (f"class {vmix_psq}" if vmix_psq else "run on Windows"),
         (PSQ_LABEL.get(vmix_psq, "-") if vmix_psq else "see raw output")],
        ["Quick estimate (PBL + wind)",
         f"PBL {blh_s}, {speed:.1f} m/s ({st_dn})", f"{st_cls} ({st_label})"],
    ]}
    agree_txt = ""
    if vmix_psq and rb is not None and elr is not None:
        classes = {"Rb": rb_cls.split()[0], "lapse": elr_cls.split()[0],
                   "vmixing": PSQ_LABEL.get(vmix_psq, "").split()[0]}
        agree_txt = (" At the simulation time the three methods give: Rb &rarr; "
                     f"<b>{rb_cls}</b>, lapse rate &rarr; <b>{elr_cls}</b>, vmixing &rarr; "
                     f"<b>class {vmix_psq} ({PSQ_LABEL.get(vmix_psq,'')})</b>.")
    stages.append({"title": "Turbulence & stability — three methods",
        "text": ("Turbulence controls how fast the plume spreads and dilutes: "
        "<b>mechanical</b> turbulence from wind shear (scales with wind speed) and "
        "<b>convective</b> turbulence from surface heating (scales with mixing depth, "
        "strongest by day). Stability is cross-checked three ways — the "
        "<b>bulk Richardson number</b> (Ri &lt; 0 unstable, 0&ndash;0.25 turbulent, &gt;0.25 "
        "stable), the <b>environmental lapse rate</b> (vs the 9.8 K/km dry adiabat), and "
        "<b>vmixing.exe</b>'s Pasquill class from <code>STABILITY.txt</code> (A very unstable "
        "&rarr; G very stable, from u*, mixing height and Monin-Obukhov length)." + agree_txt +
        " The stairs plot below compares all three over time — where they agree, the mixing "
        "regime (and hence how quickly the plume dilutes) is well constrained."),
        "img": stairs_img, "table": method_table,
        "raw": (vmix.get("raw") if vmix.get("raw") else None)})

    # --- Stage: additional factors influencing dispersion & trajectory ---
    def _fmt(v, u="", nd=2):
        return (f"{v:.{nd}f}{u}" if isinstance(v, (int, float)) and v == v else "n/a")
    ustar = vmix_ustar if vmix_ustar is not None else env.get("mean_ustar")
    zi_v = (sr.get("zi") if sr else None) or env["mean_blh"]
    z0_v = sr.get("z0") if sr else None
    zterr_v = (sr.get("zterr") if sr else None) or env.get("terrain_m")
    wmean = None; rh_sfc = None; veer = None
    if prof3d and len(prof3d) >= 2:
        ws = [l["WWND"] for l in prof3d if isinstance(l.get("WWND"), (int, float)) and l["WWND"] == l["WWND"]]
        wmean = (sum(ws) / len(ws)) if ws else None
        rh_sfc = prof3d[0].get("RELH")
        def _wd(u, v):
            return (270.0 - math.degrees(math.atan2(v, u))) % 360.0
        _d0 = _wd(prof3d[0]["UWND"], prof3d[0]["VWND"])
        _d1 = _wd(prof3d[-1]["UWND"], prof3d[-1]["VWND"])
        veer = abs((_d1 - _d0 + 180) % 360 - 180)
    if wmean is None:
        w_desc = "n/a"
    elif wmean > 0.02:
        w_desc = "subsidence (sinking) — traps the plume in a shallow layer near the surface"
    elif wmean < -0.02:
        w_desc = "ascent (rising) — lofts the plume aloft, extending its transport range"
    else:
        w_desc = "weak vertical motion"
    coastal = (min(env.get("mean_blh") or 999, 999) and abs(lat) < 60)
    factor_table = {"headers": ["Factor", "Value", "How it shapes the dispersion / trajectory"], "rows": [
        ["Friction velocity u*", _fmt(ustar, " m/s"),
         "intensity of mechanical (shear) turbulence — higher = faster mixing & dilution"],
        ["Vertical eddy diffusivity Kz", _fmt(kz_v, " m²/s", 0),
         "how fast the plume is mixed vertically through the boundary layer"],
        ["Mixing height Zi", _fmt(zi_v, " m", 0),
         "depth the plume dilutes through; a low Zi concentrates the activity near the ground"],
        ["Surface roughness z0", _fmt(z0_v, " m"),
         "rougher land generates more mechanical turbulence near the surface"],
        ["Terrain height", _fmt(zterr_v, " m", 0),
         "topography channels and lifts the flow, bending the trajectory"],
        ["Vertical motion (ω)", w_desc, "sets whether the plume stays low or is carried aloft"],
        ["Wind veering with height", _fmt(veer, "°", 0),
         "directional shear fans the plume sideways and curves the trajectory with height"],
        ["Relative humidity (near-surface)", _fmt(rh_sfc, " %", 0),
         "high humidity boosts wet scavenging and hygroscopic growth of particles"],
        ["Dry deposition velocity", "~0.01 m/s (particulates)",
         "continuous gravitational/surface removal along the whole path (gases like Xe do not deposit)"],
    ]}
    stages.append({"title": "Additional factors influencing the dispersion",
        "text": ("Beyond wind and stability, several other parameters shape the plume and its "
        "path. <b>Turbulence intensity</b> (friction velocity u* and eddy diffusivity Kz) and "
        "<b>mixing height</b> set how quickly the release is diluted; <b>surface roughness</b> "
        "and <b>terrain</b> add mechanical turbulence and steer the flow; <b>vertical motion</b> "
        "decides whether the plume hugs the surface or is lofted aloft; and <b>wind veering with "
        "height</b> spreads the plume horizontally and curves the trajectory. <b>Humidity</b> "
        "controls wet scavenging efficiency and particle growth, while <b>dry deposition</b> "
        "steadily removes material along the track. Because most NPPs sit on the <b>coast</b>, "
        "sea-breeze circulations and the thermal internal boundary layer can also recirculate or "
        "fumigate a coastal release. The table lists each factor with its value at this site and "
        "time and how it contributes to why the trajectory and dispersion look the way they do."),
        "img": None, "table": factor_table})

    # --- Stage 3: transport pathway (+ HYSPLIT trajectory from the source) ---
    traj_img = None; traj_note = " In Section 4 you can also run this HYSPLIT trajectory manually."
    try:
        import datetime as _dt
        _sd = _dt.datetime.strptime(str(start_ymd), "%Y%m%d")
        _rh = int(min(max(int(days) * 24, 24), 96))
        _tr = run_trajectory(MONTHS[_sd.month - 1], _sd.year, _sd.day, int(hour),
                             [{"name": name, "lat": lat, "lon": lon, "elev": 10.0}],
                             _rh, (country if country in COUNTRY_BBOX else None), source)
        if _tr.get("ok"):
            traj_img = _tr.get("top")
            traj_note = (" The HYSPLIT trajectory below is the <b>actual curved path</b> the "
                         f"air parcel follows over {_rh} h — its bending reflects the changing "
                         "wind with time and height, which a straight bearing cannot capture.")
        elif _tr.get("error"):
            traj_note = (" <i>The HYSPLIT trajectory (Windows-only) will render here once run.</i>"
                         + f" [{_tr.get('error','')[:80]}]")
    except Exception:
        pass
    stages.append({"title": "3. Transport pathway",
        "text": (f"The straight-line bearing from the source to <b>{country}</b> "
        f"(capital) is <b>{bearing:.0f}°</b>, at a distance of <b>{dist:.0f} km</b>. "
        f"The mean transport heads toward <b>{env['to_dir']:.0f}°</b>, which is "
        f"<b>{align:.0f}°</b> away from that bearing — "
        + ("<b>so the air does head toward " + country + "</b>."
           if heads_toward else
           "<b>so on average the air is NOT directed at " + country + "</b> during this period.")
        + (f" At {speed:.1f} m/s the parcel would need roughly <b>{travel_h:.0f} h "
           f"({travel_h/24:.1f} days)</b> to cover the distance."
           if travel_h is not None else "")
        + traj_note),
        "img": traj_img})

    # --- Stage 4: dispersion footprint ---
    img4 = None; reach_ratio = None; gaussian_reaches = False
    gaussian_receptor_activity = None; gaussian_coverage_area = None
    span = max(20.0, min(60.0, dist / 90.0 + 12.0))
    try:
        LON, LAT, C = RD.gaussian_plume_grid(lat, lon, env["mean_u"], env["mean_v"],
                                             Q=1e12, half_life_h=192.0,
                                             span_deg=span, spread_deg=env["dir_std"])
        cmax = float(np.nanmax(C)) if np.isfinite(C).any() else 0.0
        ct = grid_receptor_activity(LON, LAT, C, country, tgt)
        gaussian_receptor_activity = ct
        gaussian_reaches, reach_ratio, _reach_setting = dispersion_reach_decision(ct, cmax)
        _ga = RD.plume_coverage_area_km2(LAT, LON, C, threshold_frac=1e-3)
        gaussian_coverage_area = _ga["area_km2"]
        png = RD.plot_dispersion(LON, LAT, C, (lat, lon), tgt, name, country,
                                 conc_at_target=ct, reaches=gaussian_reaches,
                                 u_ms=env["mean_u"], v_ms=env["mean_v"])
        img4 = "data:image/png;base64," + base64.b64encode(png).decode()
    except Exception:
        pass
    # HYSPLIT concentration run (hycs_std) — the ONE AND ONLY HYSPLIT dispersion run for the whole
    # section. dose_control=True makes it write the .bat-style CONTROL (C137+I131, levels
    # 0/10/20/30) so the SAME cdump is reused for the plume image AND decayed into effective
    # dose by condecay->con2rem. Particle settings are read from the proven batch.
    hys_img = None; hys_note = ""; hysplit_coverage_area = None; _cc = None
    try:
        _cc = run_hysplit_dispersion(lat, lon, name, country, tgt, start_ymd, int(hour),
                                     int(days) * 24, source, 20.0,
                                     numpar=numpar, maxpar=maxpar, part_output=part_output,
                                     dose_control=True)
        if _cc.get("ok"):
            hys_img = _cc.get("full_fig") or _cc.get("fig")
            hysplit_coverage_area = _cc.get("coverage_area_km2")
            hys_note = (" Beside it is the <b>full HYSPLIT particle model</b> (hycs_std) "
                        "concentration field — individual particles advected + turbulently "
                        "mixed, coloured by quartile, which captures detail the Gaussian model cannot. "
                        f"Particle settings match <code>{particle_cfg['source']}</code>: "
                        f"<b>NUMPAR={numpar}</b>, <b>MAXPAR={maxpar}</b>.")
        elif _cc.get("error"):
            hys_note = (" <i>The HYSPLIT concentration run (hycs_std, Windows-only) will render "
                        "beside the Gaussian plume once run.</i>"
                        + f" [{_cc.get('error','')[:80]}]")
    except Exception:
        pass

    # Eulerian fixed-grid advection-diffusion, using the same source, receptor,
    # period, ERA5 source environment, half-life and comparison span as Gaussian.
    eulerian_img = None; eulerian_coverage_area = None; eulerian_note = ""; _eu = None
    try:
        _eu = run_eulerian(lat, lon, name, country, start_ymd, int(hour), int(days), source,
                           half_life_h=192.0, K=5000.0, v_dep=0.005,
                           span_deg=span, source_env=env)
        if _eu.get("ok"):
            eulerian_img = _eu.get("fig")
            eulerian_coverage_area = _eu.get("coverage_area_km2")
            eulerian_note = (" The <b>Eulerian fixed-grid model</b> solves advection–diffusion "
                              "with the release-time ERA5 wind field, K=5000 m²/s and "
                              "v<sub>d</sub>=0.005 m/s over the same duration.")
        elif _eu.get("error"):
            eulerian_note = f" <i>Eulerian model unavailable: {_eu.get('error','')[:100]}</i>"
    except Exception as _ee:
        eulerian_note = f" <i>Eulerian model error: {str(_ee)[:100]}</i>"

    imgs = [
        {"src": img4, "caption": "Gaussian plume model" +
         (f" — coverage {gaussian_coverage_area:,.1f} km²"
          if gaussian_coverage_area is not None else ""),
         "unavailable": "Gaussian plume calculation did not produce a footprint."},
        {"src": hys_img, "caption": "HYSPLIT concentration (hycs_std)" +
         (f" — coverage {hysplit_coverage_area:,.1f} km²"
          if hysplit_coverage_area is not None else ""),
         "unavailable": ((_cc or {}).get("error") or
                         "HYSPLIT did not produce a concentration footprint.")},
        {"src": eulerian_img, "caption": "Eulerian grid advection–diffusion "
         "(K=5000 m²/s, vₑ=0.005 m/s)" +
         (f" — coverage {eulerian_coverage_area:,.1f} km²"
          if eulerian_coverage_area is not None else ""),
         "unavailable": ((_eu or {}).get("error") or
                         "Eulerian calculation did not produce a footprint.")},
    ]
    def _comparison_status(result):
        if not result or not result.get("ok"):
            return "unavailable"
        return "reaches" if result.get("reaches") else "misses"

    comparison_rows = [
        ["Gaussian", "Analytic steady plume", "Period-mean ERA5 wind",
         (("reaches" if gaussian_reaches else "misses")
          if reach_ratio is not None and img4 else "unavailable"),
         (f"{gaussian_coverage_area:,.1f}" if gaussian_coverage_area is not None else "n/a")],
        ["HYSPLIT", "Lagrangian particles", "Time-varying ARL meteorology",
         _comparison_status(_cc),
         (f"{hysplit_coverage_area:,.1f}" if hysplit_coverage_area is not None else "n/a")],
        ["Eulerian", "Fixed-grid advection–diffusion", "Release-time ERA5 spatial wind",
         _comparison_status(_eu),
         (f"{eulerian_coverage_area:,.1f}" if eulerian_coverage_area is not None else "n/a")],
    ]
    stages.append({"title": "4. Dispersion footprint (from the NPP source)",
        "text": ("A release is now dispersed from the source. The plume centreline "
        f"follows the mean wind toward the {_compass16(env['to_dir'])}, widening as a fan "
        f"of about ±{env['dir_std']:.0f}° because of the wind-direction "
        "variability. Concentration falls with distance (lateral spread + vertical mixing) "
        "and with radioactive decay along the travel time. "
        + (f"At the receptor the relative column concentration is about "
           f"<b>{reach_ratio*100:.2g}% of the peak</b> — "
           + ("the plume reaches " + country + "." if gaussian_reaches
              else "essentially the plume misses " + country + ".")
           if reach_ratio is not None else "")
        + (f" The Gaussian plume coverage area is <b>{gaussian_coverage_area:,.1f} km²</b> "
           "at the 0.1%-of-peak threshold." if gaussian_coverage_area is not None else "")
        + (f" The HYSPLIT full-run coverage area is <b>{hysplit_coverage_area:,.1f} km²</b> "
           "using the same threshold." if hysplit_coverage_area is not None else "")
        + (f" The Eulerian coverage area is <b>{eulerian_coverage_area:,.1f} km²</b> "
           "using the same threshold." if eulerian_coverage_area is not None else "")
        + hys_note + eulerian_note
        + " Colours are normalised within each model, so compare plume direction, shape, "
          "receptor reach and coverage rather than matching colours as absolute concentrations."),
        "img": None, "imgs": imgs, "layout": "three-column",
        "table": {"headers": ["Approach", "Representation", "Meteorological driver",
                               f"Receptor ({country})", "Coverage (km²)"],
                  "rows": comparison_rows}})

    # --- Stage 4b: how the weather drives this dispersion (weather -> dispersion) ---
    try:
        blh = env.get("mean_blh"); precip = env.get("total_precip") or 0.0

        def _clamp(x):
            return max(0.0, min(1.0, x))
        drivers = [
            {"name": "Wind alignment", "favor": _clamp(1 - align / 90.0),
             "detail": f"transport {env['to_dir']:.0f}° vs bearing {bearing:.0f}° (off {align:.0f}°)"},
            {"name": "Wind speed", "favor": _clamp(speed / 8.0),
             "detail": f"{speed:.1f} m/s" + (f" → ~{travel_h:.0f} h to receptor" if travel_h else "")},
            {"name": "Directional steadiness", "favor": _clamp(1 - env['dir_std'] / 60.0),
             "detail": f"±{env['dir_std']:.0f}° wind-direction spread"},
        ]
        if rem_i131 is not None:
            drivers.append({"name": "Radioactive survival", "favor": _clamp(rem_i131),
                            "detail": f"{rem_i131*100:.0f}% of I-131 remains after transit"})
        drivers.append({"name": "Rain scavenging", "favor": _clamp(1 - precip / 20.0),
                        "detail": f"{precip:.1f} mm precip (more rain = more wash-out)"})
        if blh is not None:
            drivers.append({"name": "Shallow mixing (ground impact)", "favor": _clamp(1 - blh / 1500.0),
                            "detail": f"PBL {blh:.0f} m (shallow keeps the plume concentrated)"})
        reach_txt = (f"{reach_ratio*100:.2g}% of peak at receptor" if reach_ratio is not None else "n/a")
        dpng = RD.plot_weather_drivers(
            drivers, title=f"Weather drivers of dispersion toward {country} — reach {reach_txt}")
        stages.append({"title": "4b. How the weather drives this dispersion",
            "text": ("Each bar scores how <b>favourable</b> a weather factor is for carrying the "
            "release toward <b>" + country + "</b> (green = favourable, red = works against it), "
            "making the <b>weather → dispersion</b> link explicit: wind <b>alignment</b> and "
            "<b>speed</b> decide whether and how fast the plume heads to the receptor, directional "
            "<b>steadiness</b> controls how coherent it stays, <b>rain</b> scavenges material out, "
            "and <b>radioactive decay</b> + <b>boundary-layer depth</b> set how much survives and "
            "how concentrated it stays near the ground."),
            "img": "data:image/png;base64," + base64.b64encode(dpng).decode()})
    except Exception as _we:
        print("[FULLSIM] weather-driver plot failed:", _we)

    # --- Stage: Lagrangian particles (PARDUMP -> plan / side / X-sect / 3-D) ---
    if part_output:
        part_imgs = []; part_note = ""
        try:
            _parts = _cc.get("particles") if isinstance(_cc, dict) else None
            if _parts:
                _pc = RD.particle_plume_coordinates(_parts, (lat, lon))
                _pm = RD.plot_particles_map(_parts, (lat, lon), tgt, name)
                if _pm:
                    part_imgs.append({"src": "data:image/png;base64," + base64.b64encode(_pm).decode(),
                                      "caption": "Plan-view map of particles"})
                _ps = RD.plot_particles_side(_parts, (lat, lon), name, coordinates=_pc)
                if _ps:
                    part_imgs.append({"src": "data:image/png;base64," + base64.b64encode(_ps).decode(),
                                      "caption": "Side view — distance along plume vs height"})
                _px = RD.plot_particles_xsect(_parts, (lat, lon), name, coordinates=_pc)
                if _px:
                    part_imgs.append({"src": "data:image/png;base64," + base64.b64encode(_px).decode(),
                                      "caption": "HYSPLIT X-sect — perpendicular to plume transport"})
                _p3 = RD.plot_particles_3d(_parts, (lat, lon), tgt, name)
                if _p3:
                    part_imgs.append({"src": "data:image/png;base64," + base64.b64encode(_p3).decode(),
                                      "caption": "3-D particle cloud (lon / lat / height)"})
                part_note = (f" {len(_parts)} particle positions were dumped (PARDUMP) and converted "
                             "with par2asc. The plume axis is estimated from the transported particle "
                             "cloud; the side view projects positions along that axis and the "
                             "<b>X-sect</b> projects them onto the vertical plane perpendicular to it."
                             + (f" The diagnosed plume bearing is <b>{_pc['bearing_deg']:.0f}°</b>."
                                if _pc else ""))
                if make_kmz:
                    try:
                        _safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name))
                        _kn = f"particles_{_safe}_{start_ymd}.kmz"
                        _kp = os.path.join(HYSPLIT_WORKING, _kn)
                        RD.particles_to_kmz(_parts, _kp, name, src=(lat, lon))
                        part_note += (f" A Google-Earth file was saved to the working folder: "
                                      f"<code>hysplit4/working/{_kn}</code>.")
                    except Exception as _ke:
                        part_note += f" (KMZ error: {_ke})"
            else:
                part_note = (" <i>Particle output (PARDUMP &rarr; par2asc, Windows) renders the plan, "
                             "side, perpendicular X-sect and 3-D views here once hycs_std has run with "
                             "particle output on.</i>")
        except Exception as _pe:
            part_note = f" <i>Particle view error: {_pe}</i>"
        stages.append({"title": "Lagrangian particles (PARDUMP)",
            "text": ("HYSPLIT is a Lagrangian model: the release is represented by many "
            "computational <b>particles</b> advected by the wind and spread by turbulence. With "
            "<code>numpar</code>/<code>maxpar</code> set in SETUP.CFG and particle output enabled, "
            "the positions are written to PARDUMP and converted to ASCII by par2asc." + part_note),
            "img": None, "imgs": part_imgs})

    # Run the effective-dose pipeline ONCE here; its results (district cum/rate +
    # cumulative & rate maps) are reused by BOTH the district table and the dose stage,
    # so con2rem is not run three more times (the old, slow path).
    dose_pipe = None
    try:
        print("[FULLSIM] decay + effective dose (reusing the single dose-CONTROL cdump) ...",
              flush=True)
        # No second hycs: the dispersion above already produced a dose-compatible cdump
        # (dose_control=True). Decay + dose it directly.
        dose_pipe = dose_chain_from_cdump(lat, lon, name, country, s_dt, int(days) * 24,
                                          conc_file="cdump")
        if not dose_pipe.get("ok"):
            print("[FULLSIM] dose:", dose_pipe.get("error"), flush=True)
    except Exception as _dpe:
        print("[FULLSIM] dose error:", _dpe, flush=True)

    # --- Stage: affected Malaysian districts (like Section 7b) ---
    if country == "Malaysia":
        dist_img = None; dist_rows = []; dist_note = ""
        try:
            D = load_districts()
            cg_rows = (dose_pipe or {}).get("decayed_districts", [])
            if D and dose_pipe and dose_pipe.get("ok") and cg_rows:
                # Deposition/concentration rows come only from CG ASCII after decay.
                dres = {"rows": [dict(r) for r in cg_rows]}
                # Join the ASCII dose grids to the same GADM district index used by
                # the concentration/deposition table. SG supplies cumulative dose;
                # DG supplies peak and time-mean effective-dose rate.
                try:
                    if dose_pipe and dose_pipe.get("ok"):
                        _bd = {int(row["di"]): row for row in dose_pipe.get("districts", [])}
                        for r in dres["rows"]:
                            _st = _bd.get(int(r["di"]))
                            if _st:
                                r["cum_dose"] = _st.get("cum_mSv")
                                r["peak_rate"] = _st.get("rate_mSvh")
                                r["avg_rate"] = _st.get("rate_mean_mSvh")
                            else:
                                # Affected concentration cell with no non-zero cell
                                # in the sparse DG/SG ASCII output means zero dose.
                                r["cum_dose"] = 0.0
                                r["peak_rate"] = 0.0
                                r["avg_rate"] = 0.0
                        dres["rows"].sort(key=lambda r: -(r.get("cum_dose") or 0))
                except Exception as _dse:
                    print("full-sim district dose merge failed:", _dse)
                aff = [r["district"] for r in dres["rows"]]
                dist_rows = dres["rows"]
                dist_img = dose_pipe.get("decayed_district_fig")
                _dfiles = (dose_pipe or {}).get("files", [])
                _dsource = (" Values were parsed directly from <code>" +
                            "</code> and <code>".join(_dfiles) +
                            "</code>. These files remain available until the next simulation starts."
                            if _dfiles else "")
                _cgdep = ", ".join((dose_pipe or {}).get("cg_dep_fields", [])) or "none"
                _cgconc = ", ".join((dose_pipe or {}).get("cg_conc_fields", [])) or "none"
                dist_note = (f" The plume touches <b>{len(aff)} Malaysian district(s)</b>; the "
                             "table lists every district with <b>post-decay CG</b> peak deposition "
                             "and air concentration, "
                             "<b>SG cumulative dose</b>, and <b>DG peak/average dose rate</b>. "
                             "Each CG/DG/SG coordinate is point-in-polygon matched to its GADM L2 "
                             "district. SG is the district's maximum cumulative grid dose; DG "
                             "peak is its maximum over all grid points/times; DG average is the "
                             "mean of the district maximum over every timestep (absent sparse "
                             f"frames count as zero). CG deposition fields: <code>{_cgdep}</code>; "
                             f"CG concentration fields: <code>{_cgconc}</code>." +
                             _dsource)
            elif not D:
                dist_note = " <i>District shapefile not found in hysplit4/working/gadm41_MYS_shp.</i>"
            else:
                _derr = (dose_pipe or {}).get("error", "CG/DG/SG produced no Malaysian district rows")
                dist_note = (" <i>Post-decay district table unavailable: " +
                             str(_derr)[:180] + ". Check the CG/DG/SG files and terminal log.</i>")
        except Exception as _e:
            dist_note = f" <i>District analysis error: {_e}</i>"
        dtab = None
        if dist_rows:
            def _f2(v):
                # No positive sparse-grid value means a physical zero, not a
                # missing join. Keep every measurement column numeric.
                return f"{v:.2e}" if isinstance(v, (int, float)) else "0.00e+00"
            dtab = {"headers": ["District", "State", "Points", "Dep max", "Conc max",
                                "Cumulative dose — SG (mSv)",
                                "Peak dose rate — DG (mSv/h)",
                                "Average dose rate — DG (mSv/h)"], "rows": [
                [r["district"], r["state"], str(r["n_points"]),
                 _f2(r["deposition"]["max"]), _f2(r["concentration"]["max"]),
                 _f2(r.get("cum_dose")), _f2(r.get("peak_rate")), _f2(r.get("avg_rate"))]
                for r in dist_rows]}
        stages.append({"title": "Affected Malaysian districts",
            "text": ("Every HYSPLIT grid point is assigned to a Malaysian district (GADM level 2) "
            "to identify exactly which districts the plume reaches — the same analysis as Section "
            "7b." + dist_note),
            "img": dist_img, "table": dtab})

    # --- Stage: effective dose — rate & cumulative (reuses the pipeline above) ---
    dose_imgs = []; dose_note = ""
    try:
        if dose_pipe and dose_pipe.get("ok"):
            if dose_pipe.get("fig_rate"):
                dose_imgs.append({"src": dose_pipe["fig_rate"],
                                  "caption": "Rate effective dose (mSv/h)"})
            if dose_pipe.get("fig"):
                dose_imgs.append({"src": dose_pipe["fig"],
                                  "caption": "Cumulative effective dose (mSv)"})
        if not dose_imgs:
            dose_note = (" <i>con2rem (Windows) renders the rate &amp; cumulative effective-dose "
                         "maps here once hycs_std + condecay have produced the dose grids.</i>")
            _err = (dose_pipe or {}).get("error")
            if _err:
                dose_note += f" [{_err[:90]}]"
    except Exception as _e:
        dose_note = f" <i>Dose calculation error: {_e}</i>"
    stages.append({"title": "Effective dose (con2rem)",
        "text": ("<b>con2rem</b> converts the HYSPLIT concentration + deposition (cdump) into "
        "<b>effective dose</b> using the cloud-shine, ground-shine and inhalation factors in "
        "<code>activity_unit.txt</code>. The raw output is in REM and is multiplied by 10 to give "
        "<b>mSv</b>. Two views are shown: the <b>rate effective dose</b> (peak mSv/h — the "
        "instantaneous radiological hazard) and the <b>cumulative effective dose</b> (total mSv "
        f"accumulated over the release — the quantity that matters for received dose in {country}). "
        "The cumulative spatial view uses the dispersion-activity quartiles with "
        "<b>alpha = 0.01</b>, so exposed-grid density strengthens the visible colour. "
        "The time series shows the rate effective dose for the <b>top 5 affected districts</b> "
        "against the <b>0.5 µSv/h</b> reference limit, with their locations mapped below."
        + dose_note),
        "img": None, "imgs": dose_imgs})

    # --- Stage: precipitation as a removal factor (wet deposition) ---
    period_h = max(int(days) * 24, 1)
    rate = env["total_precip"] / period_h            # mm/h averaged over the period
    wet_removed = None
    if rate > 0 and travel_h is not None:
        Lam = 8.0e-5 * (rate ** 0.79)                # below-cloud scavenging proxy (1/s)
        wet_removed = 1.0 - math.exp(-Lam * travel_h * 3600.0)
    precip_table = {"headers": ["Quantity", "Value"], "rows": [
        ["Total precipitation (period)", f"{env['total_precip']:.1f} mm"],
        ["Mean rate", f"{rate:.3f} mm/h"],
        ["Transit time to receptor", (f"{travel_h:.0f} h" if travel_h else "n/a")],
        ["Est. wet-removed fraction en route",
         (f"{wet_removed*100:.0f}%" if wet_removed is not None else "n/a")],
    ]}
    if wet_removed is None or env["total_precip"] < 5:
        precip_verdict = ("Little precipitation along the corridor, so <b>wet removal is "
                          "minor</b> — most airborne activity survives transit and the amount "
                          f"reaching {country} is controlled mainly by dilution and decay.")
    elif wet_removed > 0.5:
        precip_verdict = ("Heavy precipitation, so <b>wet scavenging is strong</b> — a large "
                          f"fraction of the plume rains out before reaching {country}, but the "
                          "deposited activity contaminates the ground/sea beneath the track.")
    else:
        precip_verdict = ("Moderate precipitation, so <b>wet removal noticeably reduces</b> the "
                          f"airborne activity arriving at {country}, with some ground deposition "
                          "along the path.")
    # precipitation + wind-flow map (same field as Section 1 "Total Precipitation")
    precip_img = None
    try:
        _st = enumerate_map_times(start_ymd, hour, 1)
        if _st:
            _d0, _t0 = _st[0]
            _pp = render_map_at("tp", _d0, _t0)
            if _pp:
                precip_img = "data:image/png;base64," + base64.b64encode(_pp).decode()
    except Exception:
        pass
    pathway_txt = (" Crucially, what matters is the precipitation <b>along the whole transport "
        f"path</b>, not only at the source: if the corridor between {name} and {country} is "
        "rainy, much of the plume is rained out (wet-deposited) <b>before</b> it arrives, so "
        "little airborne activity reaches the receptor — but the ground/sea beneath the track "
        "is contaminated. If the pathway is dry, the plume survives and the activity can travel "
        f"the full {dist:.0f} km to {country}. The map below shows the precipitation field with "
        "the wind flow; overlapping heavy rain on the transport corridor means strong removal en "
        "route, while a dry corridor lets the radionuclides reach the country.")
    stages.append({"title": "Precipitation & wet removal (deposition)",
        "text": ("Precipitation is a key <b>removal factor</b>: rain scavenges radionuclides "
        "out of the plume (wet deposition), reducing the airborne activity that survives to "
        "the receptor while depositing it on the surface below. The wet-removal rate rises "
        "with rainfall intensity (the HYSPLIT wet-removal constant used here is 8&times;10⁻⁵). "
        + precip_verdict + pathway_txt + " Section 4c shows the precipitation encountered along "
        "the actual trajectory, and Section 7 the ground-deposition field."),
        "img": precip_img, "table": precip_table})

    # --- Stage 5: why it disperses this way ---
    blh_txt = (f"~{env['mean_blh']:.0f} m" if env['mean_blh'] is not None else "n/a")
    decay_txt = ""
    if rem_i131 is not None:
        decay_txt = (f" Over the ~{travel_h:.0f} h transit, <b>I-131</b> decays to "
                     f"<b>{rem_i131*100:.0f}%</b> of its released activity, while "
                     f"<b>Cs-137</b> stays essentially constant ({rem_cs137*100:.1f}%).")
    wet_txt = ("Substantial precipitation" if env["total_precip"] > 50 else
               "Modest precipitation" if env["total_precip"] > 10 else "Little precipitation")
    stages.append({"title": "5. Why it disperses this way — the driving factors",
        "text": ("<b>Wind direction (advection)</b> is the primary control: the prevailing "
        f"flow toward the {_compass16(env['to_dir'])} sets where the plume goes. "
        f"<b>Wind speed ({speed:.1f} m/s)</b> controls travel time and downwind dilution "
        "— faster wind means less decay en route but stronger dilution. "
        f"<b>Directional variability ({env['dir_std']:.0f}°)</b> sets how wide the "
        f"plume spreads. <b>Boundary-layer height ({blh_txt})</b> governs vertical mixing "
        "— a deeper mixed layer dilutes the plume through a greater depth. "
        f"<b>Precipitation ({env['total_precip']:.0f} mm total)</b> drives wet deposition: "
        f"{wet_txt.lower()} over the period, so wet scavenging is "
        + ("significant — much material rains out before reaching the receptor."
           if env["total_precip"] > 50 else
           "limited — little material is removed by rain en route.") +
        f" Finally, <b>distance ({dist:.0f} km) and half-life</b> set radioactive decay:{decay_txt}"),
        "img": None})

    _flow = ["Weather input", "Source weather variables", "Local wind", "Vertical structure", "Turbulence",
             "Additional factors", "Precipitation", "Transport pathway",
             "Dispersion footprint", "Lagrangian", "Affected", "Effective dose", "Why it disperses"]
    stages.sort(key=lambda st: next((i for i, k in enumerate(_flow) if k in st["title"]), 99))
    import re as _re
    for _i, _st in enumerate(stages):
        _st["title"] = f"{_i + 1}. " + _re.sub(r"^\d+\.\s*", "", _st["title"])
    result = {"ok": True, "name": name, "country": country,
            "coord": [round(lat, 3), round(lon, 3)], "receptor": tgt,
            "period": [si, ei], "days": days,
            "diagnostics": {"speed": round(speed, 2), "from_dir": round(env["from_dir"], 0),
                            "to_dir": round(env["to_dir"], 0), "to_compass": _compass16(env["to_dir"]),
                            "dir_std": round(env["dir_std"], 0), "bearing": round(bearing, 0),
                            "align": round(align, 0), "heads_toward": bool(heads_toward),
                            "dist_km": round(dist, 0), "travel_h": (round(travel_h, 0) if travel_h else None),
                            "mean_blh": (round(env["mean_blh"], 0) if env["mean_blh"] is not None else None),
                            "mean_ustar": (round(env["mean_ustar"], 3) if env.get("mean_ustar") is not None else None),
                            "max_ustar": (round(env["max_ustar"], 3) if env.get("max_ustar") is not None else None),
                            "vmix_ustar": (round(vmix_ustar, 3) if vmix_ustar is not None else None),
                            "vertical_diffusivity_kz": (round(kz_v, 1) if kz_v is not None else None),
                            "mean_temp_c": (round(env["mean_temp_c"], 1) if env.get("mean_temp_c") is not None else None),
                            "mean_sp_hpa": (round(env["mean_sp_hpa"], 1) if env.get("mean_sp_hpa") is not None else None),
                            "mean_msl_hpa": (round(env["mean_msl_hpa"], 1) if env.get("mean_msl_hpa") is not None else None),
                            "total_precip": env["total_precip"],
                            "numpar": numpar, "maxpar": maxpar,
                            "particle_settings_source": particle_cfg["source"],
                            "stability": f"{st_cls} ({st_label})",
                            "bulk_richardson": rb, "rb_class": rb_cls,
                            "lapse_rate": elr, "lapse_class": elr_cls,
                            "wet_removed": (round(wet_removed, 3) if wet_removed is not None else None),
                            "gaussian_coverage_area_km2": (round(gaussian_coverage_area, 1)
                                                            if gaussian_coverage_area is not None else None),
                            "hysplit_coverage_area_km2": (round(hysplit_coverage_area, 1)
                                                           if hysplit_coverage_area is not None else None),
                            "eulerian_coverage_area_km2": (round(eulerian_coverage_area, 1)
                                                            if eulerian_coverage_area is not None else None),
                            "coverage_threshold_pct": 0.1,
                            "reach_ratio": (round(reach_ratio, 5) if reach_ratio is not None else None),
                            "receptor_activity": gaussian_receptor_activity,
                            "reach_activity_setting": dispersion_reach_setting()},
            "stages": stages}
    # Keep this run's CG/DG/SG/TG/dumps for audit. They are deleted only at the
    # beginning of the next simulation by cleanup_hysplit_transients().
    result["storage_cleanup"] = {"before": cleanup_before}
    result["diagnostics"]["temporary_storage_freed_mb"] = round(
        cleanup_before["bytes"] / (1024 ** 2), 1)
    return result


def receptor_reach(rows_by_traj, bbox, buffer_km=100.0, angle_buffer_deg=20.0,
                   approach_buffer_km=150.0):
    """Country entry, or directionally aligned pathway within the distance buffer."""
    per = {}; omin = float("inf"); opotential = False; oexact = False
    for tid, seq in rows_by_traj.items():
        ordered = sorted(seq, key=lambda row: abs(float(row.get("age_h", 0.0))))
        if not ordered:
            continue
        result = evaluate_focus_trajectory(
            ordered, ordered[0]["latitude"], ordered[0]["longitude"], bbox,
            buffer_km=buffer_km, angle_buffer_deg=angle_buffer_deg,
            approach_buffer_km=approach_buffer_km)
        dmin = float(result.get("nearest_km", float("inf")))
        exact = bool(result.get("exact"))
        potential = bool(result.get("potential"))
        per[tid] = {"nearest_km": round(dmin, 1), "reached": exact,
                    "exact_reached": exact, "potential_reach": potential,
                    "probable": bool(result.get("probable")),
                    "directionally_aligned": bool(result.get("directionally_aligned")),
                    "reason": result.get("reason")}
        omin = min(omin, dmin); oexact = oexact or exact
        opotential = opotential or potential
    return {"nearest_km": round(omin, 1) if omin < float("inf") else None,
            "reached": opotential, "exact_reached": oexact,
            "buffer_km": float(buffer_km),
            "approach_buffer_km": float(approach_buffer_km),
            "angle_buffer_deg": float(angle_buffer_deg), "per_traj": per}

import copy
_cmap_tp = copy.copy(plt.get_cmap("turbo"))
_cmap_tp.set_under("none")

MAP_CONFIG = {
    "t2m":  {"sn": "2t",  "label": "2 m Air Temperature (°C)",         "cmap": "Spectral_r", "levels": list(np.linspace(20, 35, 31)),  "offset": -273.15, "scale": 1},
    "msl":  {"sn": "msl", "label": "Mean Sea-Level Pressure (hPa)", "cmap": "RdYlBu_r",   "levels": list(np.linspace(995, 1025, 31)), "offset": 0, "scale": 1/100},
    "sp":   {"sn": "sp",  "label": "Surface Pressure (hPa)",        "cmap": "RdYlBu_r",   "levels": list(np.linspace(990, 1020, 31)), "offset": 0, "scale": 1/100},
    "blh":  {"sn": "blh", "label": "Boundary-Layer Height (m)",                "cmap": "YlOrBr",     "levels": list(np.linspace(0, 3000, 31)),   "offset": 0, "scale": 1},
    "zust": {"sn": "zust","label": "Friction Velocity u* (m/s)",       "cmap": "YlGnBu",     "levels": list(np.linspace(0, 1.2, 31)),    "offset": 0, "scale": 1},
    "tp":   {"sn": "tp",  "label": "Total Precipitation (mm)",      "cmap": _cmap_tp,     "levels": [0.1,0.5,1,2,5,10,15,20,30,50],   "offset": 0, "scale": 1000},
    "z":    {"sn": "z",   "label": "Geopotential Height (m)",       "cmap": "YlGnBu",     "levels": list(np.linspace(0, 1500, 31)),   "offset": 0, "scale": 1},
    "stability": {"sn": None, "label": "Atmospheric Stability (Environmental Lapse Rate)",
                  "special": "lapse_stability"},
    "bulk_ri": {"sn": None, "label": "Bulk Richardson Number (Riᵦ)",
                "special": "bulk_richardson"},
}

POINT_CONFIG = {
    "t2m":  {"sn": "2t",  "label": "2 m Air Temperature",   "unit": "°C",  "offset": -273.15, "scale": 1,     "kind": "line"},
    "msl":  {"sn": "msl", "label": "Mean Sea-Level Pressure","unit": "hPa",   "offset": 0,       "scale": 1/100, "kind": "line"},
    "sp":   {"sn": "sp",  "label": "Surface Pressure",      "unit": "hPa",   "offset": 0,       "scale": 1/100, "kind": "line"},
    "blh":  {"sn": "blh", "label": "Boundary-Layer Height", "unit": "m",     "offset": 0,       "scale": 1,     "kind": "line"},
    "zust": {"sn": "zust","label": "Friction Velocity (u*)",     "unit": "m s-1", "offset": 0,       "scale": 1,     "kind": "line"},
    "tp":   {"sn": "tp",  "label": "Total Precipitation",   "unit": "mm",    "offset": 0,       "scale": 1000,  "kind": "line"},
    "z":    {"sn": "z",   "label": "Geopotential Height",   "unit": "m",     "offset": 0,       "scale": 1,     "kind": "line"},
    "wspd": {"sn": None,  "label": "10 m Wind Speed",        "unit": "m s-1", "offset": 0,       "scale": 1,     "kind": "windrose"},
    "wdir": {"sn": None,  "label": "10 m Wind Direction",    "unit": "degree","offset": 0,       "scale": 1,     "kind": "windrose"},
    "bulk_ri": {"sn": None, "label": "Atmospheric Stability — Bulk Richardson Number",
                "unit": "dimensionless", "offset": 0, "scale": 1, "kind": "line",
                "special": "bulk_richardson"},
    "lapse_rate": {"sn": None, "label": "Atmospheric Stability — Environmental Lapse Rate",
                   "unit": "K km-1", "offset": 0, "scale": 1, "kind": "line",
                   "special": "lapse_rate"},
    "ventilation_coefficient": {
        "sn": None,
        "label": "Ventilation Coefficient (PBL-mean wind × PBLH)",
        "unit": "m2 s-1", "offset": 0, "scale": 1, "kind": "line",
        "special": "profile_derived",
    },
    "ivt": {
        "sn": None,
        "label": "Integrated Vapour Transport (1000–300 hPa)",
        "unit": "kg m-1 s-1", "offset": 0, "scale": 1, "kind": "line",
        "special": "profile_derived",
    },
}
# variable geostat: line vars + wspd + wdir (wdir guna analisis circular)
GEOSTAT_VARS = [k for k, v in POINT_CONFIG.items() if v["kind"] == "line"] + ["wspd", "wdir"]

# Conservative physical bounds followed by a rolling Hampel filter.  The filter
# preserves the time axis and replaces rejected values with NaN, so plots show a
# truthful gap and statistics/trends do not include the outlier.
_WEATHER_PHYSICAL_BOUNDS = {
    "t2m": (-100.0, 70.0), "msl": (800.0, 1100.0), "sp": (300.0, 1100.0),
    "blh": (0.0, 15000.0), "zust": (0.0, 5.0), "tp": (0.0, 1000.0),
    "wspd": (0.0, 100.0), "ratio": (0.0, float("inf")),
    "bulk_ri": (-1000.0, 1000.0), "lapse_rate": (-50.0, 50.0),
    "ventilation_coefficient": (0.0, 2.0e6), "ivt": (0.0, 1.0e4),
}


def filter_weather_outliers(values, var, window=9, n_sigma=5.0):
    """Return ``(cleaned, rejected_mask)`` using a robust weather-aware filter.

    Precipitation and ratios are evaluated on log1p scale because their valid
    distributions are strongly right-skewed. At most 5% of finite observations
    are rejected by the statistical filter; physically impossible values are
    always rejected.
    """
    a = np.asarray(values, dtype=float).copy()
    originally_finite = np.isfinite(a)
    rejected = ~np.isfinite(a)
    lo, hi = _WEATHER_PHYSICAL_BOUNDS.get(var, (-float("inf"), float("inf")))
    physical = np.isfinite(a) & ((a < lo) | (a > hi))
    rejected |= physical
    work = a.copy()
    work[rejected] = np.nan
    if var in ("tp", "ratio"):
        work = np.log1p(np.maximum(work, 0.0))

    finite_idx = np.where(np.isfinite(work))[0]
    candidates = []
    half = max(2, int(window) // 2)
    if finite_idx.size >= 7:
        for i in finite_idx:
            local = work[max(0, i - half):min(len(work), i + half + 1)]
            local = local[np.isfinite(local)]
            if local.size < 5:
                continue
            med = float(np.median(local))
            mad = float(np.median(np.abs(local - med)))
            scale = 1.4826 * mad
            if scale > 1e-12:
                score = abs(float(work[i]) - med) / scale
                if score > float(n_sigma):
                    candidates.append((score, int(i)))

    if finite_idx.size >= 4:
        vals = work[finite_idx]
        q1, q3 = np.percentile(vals, [25, 75]); iqr = float(q3 - q1)
        if iqr > 1e-12:
            fence_k = 2.0 if var in ("tp", "ratio") else 3.0
            low_fence, high_fence = q1 - fence_k * iqr, q3 + fence_k * iqr
            for i in finite_idx:
                if work[i] < low_fence or work[i] > high_fence:
                    dist = max(low_fence - work[i], work[i] - high_fence, 0.0) / iqr
                    candidates.append((float(dist + n_sigma), int(i)))

    # De-duplicate and cap statistical removal to avoid deleting a real weather
    # regime (e.g. an entire monsoon event) merely because it differs from dry days.
    best = {}
    for score, i in candidates:
        best[i] = max(score, best.get(i, -float("inf")))
    cap = max(1, int(math.ceil(finite_idx.size * 0.05))) if finite_idx.size else 0
    for i, _score in sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:cap]:
        rejected[i] = True
    a[rejected] = np.nan
    return a, rejected & originally_finite

_LOCK = threading.Lock()
_GEO_CACHE = {}
_GEO_SEASON_CACHE = {}
_GEO_PREP_CACHE = {}


def find_2d(month, year):
    p = os.path.join(BASE_DIR, f"{month}{year}2Dgrib.grib")
    return p if os.path.exists(p) else None


def available_months():
    items = []
    for f in sorted(os.listdir(BASE_DIR)):
        if f.endswith("2Dgrib.grib"):
            core = f[:-len("2Dgrib.grib")]
            for m in MONTHS:
                if core.startswith(m) and core[len(m):].isdigit():
                    items.append({"month": m, "year": int(core[len(m):])})
    items.sort(key=lambda x: (x["year"], MONTHS.index(x["month"])))
    return items


def geostat_variable_availability(start_date, days):
    """Availability metadata used by the Section-3 variable selector."""
    months, _start, _end = months_in_range(int(start_date), int(days))
    rows = []
    for key in GEOSTAT_VARS:
        cfg = POINT_CONFIG[key]
        needs_3d = key in (STABILITY_POINT_VARS | PROFILE_DERIVED_VARS)
        needs_2d = True
        missing = []
        for month, year in months:
            if needs_2d and find_2d(month, year) is None:
                missing.append(f"{month} {year} 2-D")
            if needs_3d and find_3d(month, year) is None:
                missing.append(f"{month} {year} 3-D")
        rows.append({"key": key, "label": cfg["label"], "unit": cfg.get("unit", ""),
                     "available": not missing, "pressure_level": False,
                     "requires_3d": needs_3d, "missing": missing})
    return {"variables": rows,
            "months": [f"{month} {year}" for month, year in months],
            "pressure_levels": ERA5_LEVELS}


# ==================== ERA5 data manager (download + convert to ARL) ====================
GRIB2ARL_EXE = os.path.join(HYSPLIT_EXEC, "grib2arl.exe")
ERA5_AREA = [45, 55, -15, 165]            # N, W, S, E  (matches era5download.py)
ERA5_LEVELS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600,
               550, 500, 450, 400, 350, 300, 250, 225, 200, 175, 150, 125, 100, 70, 50,
               30, 20, 10, 7, 5, 3, 2, 1]
ERA5_TIMES = ['00:00', '03:00', '06:00', '09:00', '12:00', '15:00', '18:00', '21:00']
_ERA5_JOBS = {}


def era5_grib_paths(year, month):
    mn = MONTHS[int(month) - 1]
    return {"2d": os.path.join(BASE_DIR, f"{mn}{year}2Dgrib.grib"),
            "3d": os.path.join(BASE_DIR, f"{mn}{year}3Dgrib.grib"),
            "inv": os.path.join(BASE_DIR, f"{mn}{year}Invariantgrib.grib")}


def era5_arl_path(year, month):
    return os.path.join(MET_SOURCES["ERA5"]["dir"], f"ERA{int(year) % 100:02d}{int(month):02d}")


def _sz_mb(p):
    try:
        return round(os.path.getsize(p) / 1e6, 1)
    except OSError:
        return 0.0


def era5_status(year, month):
    paths = era5_grib_paths(year, month)
    out = {k: {"file": os.path.basename(p), "exists": os.path.exists(p), "size_mb": _sz_mb(p)}
           for k, p in paths.items()}
    arl = era5_arl_path(year, month)
    out["arl"] = {"file": os.path.basename(arl), "exists": os.path.exists(arl), "size_mb": _sz_mb(arl)}
    return out


def era5_latest_available():
    """ERA5 reanalysis lags real-time by ~5-6 days. Return the most recent day that
    should already be published (for near-real-time drills)."""
    import datetime as dt
    d = dt.date.today() - dt.timedelta(days=6)
    return {"date": d.isoformat(), "year": d.year, "month": d.month,
            "month_name": MONTHS[d.month - 1], "day": d.day, "lag_days": 6}


def gdas_live_status():
    """Best-effort check whether the current GDAS week file (used as the live/forecast
    met source) is present locally."""
    import datetime as dt
    now = dt.datetime.utcnow()
    mf = met_files_for("GDAS", now, now)
    if not mf:
        return {"file": None, "exists": False, "dir": MET_SOURCES["GDAS"]["dir"]}
    d, fn = mf[-1]
    return {"file": fn, "exists": os.path.exists(os.path.join(d, fn)), "dir": d}


def _era5_retrieve(job, year, month, sets, days=None):
    try:
        import cdsapi
    except Exception:
        job["log"].append("cdsapi tidak dipasang. Jalankan: pip install cdsapi (sediakan ~/.cdsapirc).")
        job["ok"] = False; job["done"] = True; return
    try:
        c = cdsapi.Client()
    except Exception as e:
        job["log"].append("Gagal mula cdsapi Client (semak ~/.cdsapirc / kunci CDS API): " + str(e))
        job["ok"] = False; job["done"] = True; return
    paths = era5_grib_paths(year, month)
    daylist = days or [f"{i:02d}" for i in range(1, 32)]
    common = {"product_type": "reanalysis", "grid": "0.25/0.25", "time": ERA5_TIMES,
              "year": str(year), "month": f"{int(month):02d}", "day": daylist,
              "format": "grib", "area": ERA5_AREA}
    try:
        if "2d" in sets:
            if os.path.exists(paths["2d"]):
                job["log"].append("2D: DATA DAH WUJUD ! (langkau)")
            else:
                job["status"] = "Muat turun 2D (single-levels)"; job["log"].append(job["status"] + " ...")
                req = dict(common); req["variable"] = [
                    '2m_temperature', '10m_u_component_of_wind', '10m_v_component_of_wind',
                    'surface_pressure', 'boundary_layer_height', 'geopotential',
                    'friction_velocity', 'total_precipitation', 'mean_sea_level_pressure']
                c.retrieve('reanalysis-era5-single-levels', req, paths["2d"])
                job["log"].append("2D siap -> " + os.path.basename(paths["2d"]))
        if "inv" in sets:
            if os.path.exists(paths["inv"]):
                job["log"].append("Invariant: DATA DAH WUJUD ! (langkau)")
            else:
                job["status"] = "Muat turun Invariant"; job["log"].append(job["status"] + " ...")
                req = dict(common); req["variable"] = ['geopotential', 'land_sea_mask']
                req["day"] = "01"; req["time"] = "00:00"
                c.retrieve('reanalysis-era5-single-levels', req, paths["inv"])
                job["log"].append("Invariant siap -> " + os.path.basename(paths["inv"]))
        if "3d" in sets:
            if os.path.exists(paths["3d"]):
                job["log"].append("3D: DATA DAH WUJUD ! (langkau)")
            else:
                job["status"] = "Muat turun 3D (pressure-levels, besar ~GB)"
                job["log"].append(job["status"] + " ...")
                req = dict(common); req["variable"] = [
                    'temperature', 'u_component_of_wind', 'v_component_of_wind',
                    'vertical_velocity', 'relative_humidity', 'specific_humidity',
                    'geopotential']
                req["pressure_level"] = [str(l) for l in ERA5_LEVELS]
                c.retrieve('reanalysis-era5-pressure-levels', req, paths["3d"])
                job["log"].append("3D siap -> " + os.path.basename(paths["3d"]))
        job["ok"] = True; job["log"].append("Muat turun selesai.")
    except Exception as e:
        job["ok"] = False; job["log"].append("RALAT muat turun: " + str(e))
    job["done"] = True; job["status"] = "selesai"


def _era5_convert(job, year, month):
    import subprocess, glob, shutil, time as _t
    if not os.path.exists(GRIB2ARL_EXE):
        job["log"].append("grib2arl.exe tak dijumpai dalam hysplit4/exec (perlu jalan di mesin Windows).")
        job["ok"] = False; job["done"] = True; return
    paths = era5_grib_paths(year, month)
    miss = [k for k in ("2d", "3d", "inv") if not os.path.exists(paths[k])]
    if miss:
        job["log"].append("GRIB tak lengkap untuk convert (perlu 2d+3d+inv). Hilang: " + ", ".join(miss))
        job["ok"] = False; job["done"] = True; return
    target = era5_arl_path(year, month)
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
    except Exception:
        pass
    if os.path.exists(target):
        job["log"].append("ARL DATA DAH WUJUD ! -> " + os.path.basename(target))
        job["ok"] = True; job["done"] = True; return
    cmd = [GRIB2ARL_EXE, f"-i{paths['3d']}", f"-y{ERA5_AREA[0]}", f"-x{ERA5_AREA[1]}",
           "-g3", "-r12", "-p0", "-k25", f"-s{paths['2d']}", f"-c{paths['inv']}"]
    job["status"] = "Menukar GRIB -> ARL (grib2arl)"; job["log"].append(job["status"] + " ...")
    t0 = _t.time() - 2
    try:
        r = subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True, timeout=10800)
        if r.stdout:
            job["log"].append(r.stdout[-500:])
        if r.returncode != 0:
            job["log"].append("grib2arl gagal: " + (r.stderr[-400:] if r.stderr else "kod " + str(r.returncode)))
            job["ok"] = False; job["done"] = True; return
    except Exception as e:
        job["log"].append("RALAT convert: " + str(e)); job["ok"] = False; job["done"] = True; return
    # grib2arl writes DATA.ARL/ARLDATA* in cwd -> rename to ERA{yy}{mm}
    cand = None; newest = -1.0
    for pat in ("*.ARL", "DATA_ARL*", "ARLDATA*", "DATA.ARL"):
        for gpath in glob.glob(os.path.join(BASE_DIR, pat)):
            if os.path.basename(gpath).startswith("ERA"):
                continue
            mt = os.path.getmtime(gpath)
            if mt >= t0 and mt > newest:
                newest = mt; cand = gpath
    if cand:
        try:
            shutil.move(cand, target)
            job["log"].append("ARL siap -> " + os.path.basename(target)); job["ok"] = True
        except Exception as e:
            job["log"].append("Convert ok tapi gagal namakan semula: " + str(e)); job["ok"] = False
    else:
        job["log"].append("Convert jalan tapi output ARL tak dijumpai dalam folder aplikasi.")
        job["ok"] = False
    job["done"] = True; job["status"] = "selesai"


def start_era5_job(kind, year, month, sets=None, days=None):
    import uuid
    jid = uuid.uuid4().hex[:8]
    job = {"id": jid, "kind": kind, "status": "mula", "log": [], "done": False,
           "ok": None, "year": int(year), "month": int(month)}
    # Completed download logs are diagnostic only; retaining every historical
    # job makes a long-running dashboard grow indefinitely.
    completed = [key for key, old in _ERA5_JOBS.items() if old.get("done")]
    while len(_ERA5_JOBS) >= 8 and completed:
        _ERA5_JOBS.pop(completed.pop(0), None)
    _ERA5_JOBS[jid] = job

    def _run():
        if kind == "download":
            _era5_retrieve(job, int(year), int(month), sets or ["2d", "inv"], days)
        elif kind == "convert":
            _era5_convert(job, int(year), int(month))
    threading.Thread(target=_run, daemon=True).start()
    return job


def grid_axes(gid):
    Ni = ec.codes_get(gid, "Ni"); Nj = ec.codes_get(gid, "Nj")
    la1 = ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
    la2 = ec.codes_get(gid, "latitudeOfLastGridPointInDegrees")
    lo1 = ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
    lo2 = ec.codes_get(gid, "longitudeOfLastGridPointInDegrees")
    return np.linspace(la1, la2, Nj), np.linspace(lo1, lo2, Ni), Ni, Nj


def _domain_grid_descriptor(gid):
    """Compact regular-grid coordinates used to align changing ERA5 domains."""
    lats, lons, Ni, Nj = grid_axes(gid)
    key = (int(Nj), int(Ni), round(float(lats[0]), 6), round(float(lats[-1]), 6),
           round(float(lons[0]), 6), round(float(lons[-1]), 6))
    return {"key": key, "lats": np.asarray(lats, float),
            "lons": np.asarray(lons, float), "shape": (int(Nj), int(Ni))}


def _accumulate_domain_grid(groups, field, descriptor):
    """Accumulate finite values by physical grid, never by array shape alone."""
    if descriptor is None:
        return
    values = np.asarray(field, dtype=float)
    if values.shape != tuple(descriptor["shape"]):
        return
    key = descriptor["key"]
    group = groups.get(key)
    if group is None:
        group = {"lats": descriptor["lats"], "lons": descriptor["lons"],
                 "sum": np.zeros(values.shape, dtype=np.float64),
                 "count": np.zeros(values.shape, dtype=np.int32)}
        groups[key] = group
    finite = np.isfinite(values)
    if finite.any():
        group["sum"][finite] += values[finite]
        group["count"][finite] += 1


def _common_overlap_domain_mean(groups):
    """Time-weighted period mean on the exact coordinate overlap of all grids.

    ERA5 files in this workspace use several domains (281x441, 241x441 and
    241x421). Their 0.25-degree cells overlap exactly, so coordinate matching
    preserves the shared physical domain and avoids arbitrary array cropping.
    """
    entries = list(groups.values())
    if not entries:
        return np.array([[np.nan]])
    if len(entries) == 1:
        group = entries[0]
        return np.divide(group["sum"], group["count"],
                         out=np.full(group["sum"].shape, np.nan, dtype=float),
                         where=group["count"] > 0)

    def axis_keys(axis):
        return np.rint(np.asarray(axis, float) * 1_000_000.0).astype(np.int64)

    common_lat = set(axis_keys(entries[0]["lats"]).tolist())
    common_lon = set(axis_keys(entries[0]["lons"]).tolist())
    for group in entries[1:]:
        common_lat.intersection_update(axis_keys(group["lats"]).tolist())
        common_lon.intersection_update(axis_keys(group["lons"]).tolist())
    if not common_lat or not common_lon:
        # No common physical domain: retain each grid's temporal mean as an
        # independent spatial sample instead of pairing unrelated cells.
        samples = []
        for group in entries:
            mean = np.divide(group["sum"], group["count"],
                             out=np.full(group["sum"].shape, np.nan, dtype=float),
                             where=group["count"] > 0)
            samples.extend(mean[np.isfinite(mean)].tolist())
        return np.asarray(samples, float).reshape(1, -1)

    base_lat_keys = axis_keys(entries[0]["lats"])
    base_lon_keys = axis_keys(entries[0]["lons"])
    ordered_lat = [int(key) for key in base_lat_keys if int(key) in common_lat]
    ordered_lon = [int(key) for key in base_lon_keys if int(key) in common_lon]
    total_sum = np.zeros((len(ordered_lat), len(ordered_lon)), dtype=np.float64)
    total_count = np.zeros(total_sum.shape, dtype=np.int64)
    for group in entries:
        lat_map = {int(key): i for i, key in enumerate(axis_keys(group["lats"]))}
        lon_map = {int(key): i for i, key in enumerate(axis_keys(group["lons"]))}
        lat_idx = [lat_map[key] for key in ordered_lat]
        lon_idx = [lon_map[key] for key in ordered_lon]
        selector = np.ix_(lat_idx, lon_idx)
        total_sum += group["sum"][selector]
        total_count += group["count"][selector]
    return np.divide(total_sum, total_count,
                     out=np.full(total_sum.shape, np.nan, dtype=float),
                     where=total_count > 0)


def list_timestamps(path):
    seen = []; last = None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
            ec.codes_release(gid)
            key = (d, t)
            if key != last:
                if key not in seen:
                    seen.append(key)
                last = key
    seen.sort()
    return seen


def period_timestamps(path, start_date, days):
    ts = list_timestamps(path)
    if start_date is None:
        return ts
    end_date = start_date + days - 1
    out = [(d, t) for (d, t) in ts if start_date <= d <= end_date]
    return out or ts


def stamp_label(d, t):
    d = str(d)
    return f"{d[0:4]}-{d[4:6]}-{d[6:8]} {t//100:02d}:{t%100:02d}"


def read_map_fields(path, sn, date, time):
    want = {sn: None, "10u": None, "10v": None}
    lats = lons = None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
            if (d, t) != (date, time):
                past = (d, t) > (date, time)
                ec.codes_release(gid)
                if past:
                    break
                continue
            s = ec.codes_get(gid, "shortName")
            if s in want and want[s] is None:
                if lats is None:
                    lats, lons, Ni, Nj = grid_axes(gid)
                else:
                    Ni = len(lons); Nj = len(lats)
                want[s] = ec.codes_get_values(gid).reshape(Nj, Ni)
            ec.codes_release(gid)
            if all(v is not None for v in want.values()):
                break
    return lats, lons, want.get(sn), want.get("10u"), want.get("10v")


def read_lapse_stability_domain(date, time, dz_target=1500.0):
    """Environmental lapse rate and stability class over the full ERA5 domain.

    For each cell, the lower pressure level is the first model level above the
    local surface pressure. The upper level is the available level closest to
    ``lower height + dz_target``. This avoids treating below-ground 1000 hPa data
    as the atmospheric surface over elevated terrain.
    """
    year = int(date) // 10000; month = (int(date) // 100) % 100
    path3d = find_3d(MONTHS[month - 1], year)
    path2d = find_2d(MONTHS[month - 1], year)
    if not path3d:
        return None

    sp = u10 = v10 = None
    if path2d:
        l2, o2, sp, u10, v10 = read_map_fields(path2d, "sp", int(date), int(time))
    fields = {}; lats = lons = None
    with open(path3d, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); tm = ec.codes_get(gid, "validityTime")
            if (d, tm) != (int(date), int(time)):
                past = (d, tm) > (int(date), int(time))
                ec.codes_release(gid)
                if past:
                    break
                continue
            sn = ec.codes_get(gid, "shortName")
            level = int(ec.codes_get(gid, "level"))
            if sn in ("t", "z") and level >= 700:
                if lats is None:
                    lats, lons, Ni, Nj = grid_axes(gid)
                else:
                    Ni = len(lons); Nj = len(lats)
                fields.setdefault(level, {})[sn] = ec.codes_get_values(gid).reshape(Nj, Ni)
            ec.codes_release(gid)

    levels = sorted((p for p, v in fields.items() if "t" in v and "z" in v), reverse=True)
    if len(levels) < 2 or lats is None:
        return None
    temp = np.stack([fields[p]["t"] for p in levels], axis=0).astype(float)
    hgt = np.stack([fields[p]["z"] / 9.80665 for p in levels], axis=0).astype(float)
    valid = np.isfinite(temp) & np.isfinite(hgt)
    if sp is not None and np.shape(sp) == np.shape(temp[0]):
        sp_hpa = np.asarray(sp, dtype=float)
        if np.nanmedian(sp_hpa) > 2000:
            sp_hpa = sp_hpa / 100.0
        pressure = np.asarray(levels, dtype=float)[:, None, None]
        valid &= pressure <= sp_hpa[None, :, :] + 1.0

    has_lower = np.any(valid, axis=0)
    lower_idx = np.argmax(valid, axis=0)
    lower_t = np.take_along_axis(temp, lower_idx[None, :, :], axis=0)[0]
    lower_z = np.take_along_axis(hgt, lower_idx[None, :, :], axis=0)[0]
    top_valid = valid & (hgt >= lower_z[None, :, :] + 50.0)
    has_top = np.any(top_valid, axis=0)
    delta = np.where(top_valid, np.abs(hgt - (lower_z[None, :, :] + float(dz_target))), np.inf)
    top_idx = np.argmin(delta, axis=0)
    top_t = np.take_along_axis(temp, top_idx[None, :, :], axis=0)[0]
    top_z = np.take_along_axis(hgt, top_idx[None, :, :], axis=0)[0]
    dz_km = (top_z - lower_z) / 1000.0
    lapse = np.full(dz_km.shape, np.nan, dtype=float)
    lapse_ok = has_lower & has_top & (dz_km >= 0.05)
    np.divide(lower_t - top_t, dz_km, out=lapse, where=lapse_ok)

    # Same thresholds as env_lapse_rate(), used elsewhere in this dashboard.
    stability = np.full(lapse.shape, np.nan)
    stability[np.isfinite(lapse) & (lapse < 0.0)] = 0       # inversion / very stable
    stability[np.isfinite(lapse) & (lapse >= 0.0) & (lapse < 5.5)] = 1
    stability[np.isfinite(lapse) & (lapse >= 5.5) & (lapse < 9.8)] = 2
    stability[np.isfinite(lapse) & (lapse >= 9.8)] = 3
    return {"lats": lats, "lons": lons, "lapse": lapse, "stability": stability,
            "u10": u10, "v10": v10, "levels": levels, "dz_target_m": float(dz_target)}


def read_bulk_richardson_domain(date, time, dz_target=1000.0):
    """Vectorised bulk Richardson number over the ERA5 domain.

    This is deliberately a single GRIB pass for the selected timestamp. Only T, Z,
    U and V at pressure levels >=700 hPa are retained as float32 arrays. The lower
    level is the first valid pressure level above the local surface; the upper level
    is nearest lower+``dz_target``. A two-entry cache avoids repeating this expensive
    read when the same frame is displayed again.
    """
    key = (int(date), int(time), float(dz_target))
    cached = _DOMAIN_BULK_RI_CACHE.get(key)
    if cached is not None:
        return cached
    year = int(date) // 10000; month = (int(date) // 100) % 100
    path3d = find_3d(MONTHS[month - 1], year)
    path2d = find_2d(MONTHS[month - 1], year)
    if not path3d:
        return None

    sp = u10 = v10 = None
    if path2d:
        _l2, _o2, sp, u10, v10 = read_map_fields(path2d, "sp", int(date), int(time))
    fields = {}; lats = lons = None
    with open(path3d, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); tm = ec.codes_get(gid, "validityTime")
            if (d, tm) != (int(date), int(time)):
                past = (d, tm) > (int(date), int(time))
                ec.codes_release(gid)
                if past:
                    break
                continue
            sn = ec.codes_get(gid, "shortName")
            level = int(ec.codes_get(gid, "level"))
            if sn in ("t", "z", "u", "v") and level >= 700:
                if lats is None:
                    lats, lons, Ni, Nj = grid_axes(gid)
                else:
                    Ni = len(lons); Nj = len(lats)
                values = np.asarray(ec.codes_get_values(gid), dtype=np.float32).reshape(Nj, Ni)
                fields.setdefault(level, {})[sn] = values
            ec.codes_release(gid)

    levels = sorted((p for p, vals in fields.items()
                     if all(sn in vals for sn in ("t", "z", "u", "v"))), reverse=True)
    if len(levels) < 2 or lats is None:
        return None
    temp = np.stack([fields[p]["t"] for p in levels], axis=0)
    hgt = np.stack([fields[p]["z"] for p in levels], axis=0) / np.float32(9.80665)
    uwnd = np.stack([fields[p]["u"] for p in levels], axis=0)
    vwnd = np.stack([fields[p]["v"] for p in levels], axis=0)
    del fields
    valid = np.isfinite(temp) & np.isfinite(hgt) & np.isfinite(uwnd) & np.isfinite(vwnd)
    pressure_levels = np.asarray(levels, dtype=np.float32)
    if sp is not None and np.shape(sp) == np.shape(temp[0]):
        sp_hpa = np.asarray(sp, dtype=np.float32)
        if np.nanmedian(sp_hpa) > 2000:
            sp_hpa = sp_hpa / np.float32(100.0)
        valid &= pressure_levels[:, None, None] <= sp_hpa[None, :, :] + 1.0

    has_lower = np.any(valid, axis=0)
    lower_idx = np.argmax(valid, axis=0)
    lower_z = np.take_along_axis(hgt, lower_idx[None], axis=0)[0]
    top_valid = valid & (hgt >= lower_z[None] + 50.0)
    has_top = np.any(top_valid, axis=0)
    target_z = lower_z[None] + np.float32(dz_target)
    top_idx = np.argmin(np.where(top_valid, np.abs(hgt - target_z), np.inf), axis=0)

    def _take(arr, idx):
        return np.take_along_axis(arr, idx[None], axis=0)[0]

    lower_t = _take(temp, lower_idx); top_t = _take(temp, top_idx)
    lower_u = _take(uwnd, lower_idx); top_u = _take(uwnd, top_idx)
    lower_v = _take(vwnd, lower_idx); top_v = _take(vwnd, top_idx)
    top_z = _take(hgt, top_idx)
    lower_p = pressure_levels[lower_idx]; top_p = pressure_levels[top_idx]
    lower_theta = lower_t * np.power(1000.0 / lower_p, 0.2854)
    top_theta = top_t * np.power(1000.0 / top_p, 0.2854)
    theta_mean = 0.5 * (lower_theta + top_theta)
    dz = top_z - lower_z
    shear2 = (top_u - lower_u) ** 2 + (top_v - lower_v) ** 2
    good = (has_lower & has_top & np.isfinite(theta_mean) & (theta_mean > 0) &
            (dz >= 50.0) & np.isfinite(shear2) & (shear2 >= 1.0e-4))
    ri = np.full(lower_z.shape, np.nan, dtype=np.float32)
    ri[good] = (np.float32(9.80665) * dz[good] *
                (top_theta[good] - lower_theta[good]) /
                (theta_mean[good] * shear2[good]))
    result = {"lats": lats, "lons": lons, "ri": ri, "u10": u10, "v10": v10,
              "levels": levels, "dz_target_m": float(dz_target)}
    if len(_DOMAIN_BULK_RI_CACHE) >= 2:
        _DOMAIN_BULK_RI_CACHE.pop(next(iter(_DOMAIN_BULK_RI_CACHE)))
    _DOMAIN_BULK_RI_CACHE[key] = result
    return result


def extract_points(path, locs, var, start_date, days):
    cfg = POINT_CONFIG[var]
    is_wind = cfg["kind"] == "windrose"
    need = ["10u", "10v"] if is_wind else [cfg["sn"]]
    end_date = (start_date + days - 1) if start_date else None
    data = [{s: {} for s in need} for _ in locs]
    stampset = []
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
            if start_date and d > end_date:
                ec.codes_release(gid); break
            if start_date and d < start_date:
                ec.codes_release(gid); continue
            s = ec.codes_get(gid, "shortName")
            if s not in need:
                ec.codes_release(gid); continue
            stamp = stamp_label(d, t)
            if stamp not in stampset:
                stampset.append(stamp)
            for i, loc in enumerate(locs):
                nr = ec.codes_grib_find_nearest(gid, loc["lat"], loc["lon"])[0]
                data[i][s][stamp] = nr["value"]
            ec.codes_release(gid)
    times = stampset
    series = []
    for i in range(len(locs)):
        if is_wind:
            u = np.array([data[i]["10u"].get(tm, np.nan) for tm in times])
            v = np.array([data[i]["10v"].get(tm, np.nan) for tm in times])
            series.append({"wspd": np.sqrt(u**2 + v**2),
                           "wdir": (270.0 - np.degrees(np.arctan2(v, u))) % 360.0})
        else:
            raw = np.array([data[i][cfg["sn"]].get(tm, np.nan) for tm in times])
            series.append({"val": raw * cfg["scale"] + cfg["offset"]})
    return times, series


# ---- Elevasi -> pressure -> data 3D (fallback 2D untuk variable permukaan) ----
STD_LEVELS_3D = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700,
                 650, 600, 550, 500, 450, 400, 350, 300, 250, 225, 200, 175,
                 150, 125, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1]
# variable yang ADA dalam data 3D (aras tekanan). Yang lain = permukaan (2D) sahaja.
VAR_3D = {
    "t2m":  {"sn3d": ["t"],      "kind": "scalar", "conv": lambda v: v - 273.15},
    "z":    {"sn3d": ["z"],      "kind": "scalar", "conv": lambda v: v / 9.80665},
    "wspd": {"sn3d": ["u", "v"], "kind": "wind"},
    "wdir": {"sn3d": ["u", "v"], "kind": "wind"},
}
SURFACE_ONLY_VARS = {"msl", "sp", "blh", "zust", "tp"}


def find_3d(month, year):
    p = os.path.join(BASE_DIR, f"{month}{year}3Dgrib.grib")
    return p if os.path.exists(p) else None


def pressure_from_elev(h):
    """Elevasi (m AGL) -> tekanan (hPa) guna atmosfera piawai."""
    h = max(0.0, float(h))
    return 1013.25 * (1.0 - 2.25577e-5 * h) ** 5.25588


def nearest_level(h):
    p = pressure_from_elev(h)
    return min(STD_LEVELS_3D, key=lambda L: abs(L - p))


def extract_points_3d(path3d, locs, var, start_date, days):
    """Extract variable 3D pada aras pressure setiap lokasi (ikut elevasinya)."""
    info = VAR_3D[var]; need = set(info["sn3d"])
    loclev = [nearest_level(l.get("elev", 10.0)) for l in locs]
    wantlev = set(loclev)
    end_date = (start_date + days - 1) if start_date else None
    data = [{sn: {} for sn in need} for _ in locs]
    stampset = []
    with open(path3d, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
            if start_date and d > end_date:
                ec.codes_release(gid); break
            if start_date and d < start_date:
                ec.codes_release(gid); continue
            lv = ec.codes_get(gid, "level"); sn = ec.codes_get(gid, "shortName")
            if lv not in wantlev or sn not in need:
                ec.codes_release(gid); continue
            stamp = stamp_label(d, t)
            if stamp not in stampset:
                stampset.append(stamp)
            for i, l in enumerate(locs):
                if loclev[i] == lv:
                    nr = ec.codes_grib_find_nearest(gid, l["lat"], l["lon"])[0]
                    data[i][sn][stamp] = nr["value"]
            ec.codes_release(gid)
    times = stampset
    series = []
    for i in range(len(locs)):
        if info["kind"] == "wind":
            u = np.array([data[i]["u"].get(tm, np.nan) for tm in times])
            v = np.array([data[i]["v"].get(tm, np.nan) for tm in times])
            series.append({"wspd": np.sqrt(u**2 + v**2),
                           "wdir": (270.0 - np.degrees(np.arctan2(v, u))) % 360.0})
        else:
            sn0 = info["sn3d"][0]
            raw = np.array([data[i][sn0].get(tm, np.nan) for tm in times])
            series.append({"val": info["conv"](raw)})
    return times, series, loclev


def months_in_range(start_date, days):
    """Monthly files covering the inclusive ``days``-long window + integer bounds."""
    import datetime as dt
    sdt = dt.datetime.strptime(str(int(start_date)), "%Y%m%d")
    # ``days`` is a duration/count: one day means the selected start date only.
    edt = sdt + dt.timedelta(days=max(1, int(days)) - 1)
    out = []; y, m = sdt.year, sdt.month
    while (y, m) <= (edt.year, edt.month):
        out.append((MONTHS[m - 1], y))
        if m == 12:
            y += 1; m = 1
        else:
            m += 1
    return out, int(sdt.strftime("%Y%m%d")), int(edt.strftime("%Y%m%d"))


def extract_points_multi(mylist, locs, var, start_int, end_int):
    """Extract siri masa titik merentas BANYAK fail bulanan (2D permukaan)."""
    cfg = POINT_CONFIG[var]; is_wind = cfg["kind"] == "windrose"
    need = ["10u", "10v"] if is_wind else [cfg["sn"]]
    data = [{sn: {} for sn in need} for _ in locs]
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        with open(path, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > end_int:
                    ec.codes_release(gid); break
                if d < start_int:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn not in need:
                    ec.codes_release(gid); continue
                t = ec.codes_get(gid, "validityTime")
                stamp = stamp_label(d, t)
                for i, loc in enumerate(locs):
                    nr = ec.codes_grib_find_nearest(gid, loc["lat"], loc["lon"])[0]
                    data[i][sn][stamp] = nr["value"]
                ec.codes_release(gid)
    times = sorted({tm for i in range(len(locs)) for sn in need for tm in data[i][sn]})
    series = []
    for i in range(len(locs)):
        if is_wind:
            u = np.array([data[i]["10u"].get(tm, np.nan) for tm in times])
            v = np.array([data[i]["10v"].get(tm, np.nan) for tm in times])
            series.append({"wspd": np.sqrt(u**2 + v**2),
                           "wdir": (270.0 - np.degrees(np.arctan2(v, u))) % 360.0})
        else:
            raw = np.array([data[i][cfg["sn"]].get(tm, np.nan) for tm in times])
            series.append({"val": raw * cfg["scale"] + cfg["offset"]})
    return times, series


STABILITY_POINT_VARS = {"bulk_ri", "lapse_rate"}
PROFILE_DERIVED_VARS = {"ventilation_coefficient", "ivt"}


def _specific_humidity_from_rh(temp_k, rh, pressure_hpa):
    """Specific humidity (kg/kg) from temperature, RH and pressure.

    ERA5 pressure-level archives created by older versions of this dashboard
    contain relative humidity rather than ``q``.  The Bolton saturation-vapour
    approximation keeps IVT available for those archives while new downloads
    include native ERA5 specific humidity.
    """
    try:
        temp_k = float(temp_k); rh = float(rh); pressure_hpa = float(pressure_hpa)
    except (TypeError, ValueError):
        return float("nan")
    if not all(math.isfinite(v) for v in (temp_k, rh, pressure_hpa)) or pressure_hpa <= 0:
        return float("nan")
    rh_fraction = rh / 100.0 if rh > 1.5 else rh
    rh_fraction = min(1.2, max(0.0, rh_fraction))
    temp_c = temp_k - 273.15
    es_hpa = 6.112 * math.exp(17.67 * temp_c / (temp_c + 243.5))
    vapour_hpa = min(rh_fraction * es_hpa, pressure_hpa * 0.99)
    return 0.622 * vapour_hpa / max(pressure_hpa - 0.378 * vapour_hpa, 1.0e-6)


def _profile_ventilation_coefficient(profile, pblh_m, surface_pressure_pa=None):
    """VC = mean scalar wind speed within the PBL multiplied by PBL height."""
    try:
        pblh_m = float(pblh_m)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(pblh_m) or pblh_m < 0:
        return float("nan")
    sp_hpa = float(surface_pressure_pa) if surface_pressure_pa is not None else float("nan")
    if math.isfinite(sp_hpa) and sp_hpa > 2000.0:
        sp_hpa /= 100.0
    levels = []
    for pressure, rec in (profile or {}).items():
        try:
            pressure = float(pressure); height = float(rec["z"]) / 9.80665
            u = float(rec["u"]); v = float(rec["v"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(sp_hpa) and pressure > sp_hpa + 1.0:
            continue
        if all(math.isfinite(x) for x in (height, u, v)):
            levels.append((height, math.hypot(u, v)))
    if not levels:
        return float("nan")
    levels.sort()
    base_height = levels[0][0]
    speeds = [speed for height, speed in levels if height - base_height <= pblh_m + 50.0]
    if not speeds:
        speeds = [levels[0][1]]
    return float(np.mean(speeds) * pblh_m)


def _profile_ivt(profile, surface_pressure_pa=None, top_hpa=300.0):
    """Pressure-integrated horizontal water-vapour transport magnitude.

    IVT = sqrt[(1/g integral(q*u dp))^2 + (1/g integral(q*v dp))^2]
    over valid pressure levels from the local surface to 300 hPa.
    """
    sp_hpa = float(surface_pressure_pa) if surface_pressure_pa is not None else float("nan")
    if math.isfinite(sp_hpa) and sp_hpa > 2000.0:
        sp_hpa /= 100.0
    rows = []
    for pressure, rec in (profile or {}).items():
        try:
            pressure = float(pressure); u = float(rec["u"]); v = float(rec["v"])
        except (KeyError, TypeError, ValueError):
            continue
        if pressure < float(top_hpa) or pressure > 1000.0:
            continue
        if math.isfinite(sp_hpa) and pressure > sp_hpa + 1.0:
            continue
        q = rec.get("q")
        try:
            q = float(q)
        except (TypeError, ValueError):
            q = float("nan")
        if not math.isfinite(q):
            q = _specific_humidity_from_rh(rec.get("t"), rec.get("r"), pressure)
        if all(math.isfinite(x) for x in (u, v, q)) and q >= 0:
            rows.append((pressure, q, u, v))
    rows.sort(reverse=True)
    if len(rows) < 2:
        return float("nan")
    flux_u = 0.0; flux_v = 0.0
    for upper, lower in zip(rows[:-1], rows[1:]):
        p1, q1, u1, v1 = upper; p2, q2, u2, v2 = lower
        dp_pa = abs(p1 - p2) * 100.0
        flux_u += 0.5 * (q1 * u1 + q2 * u2) * dp_pa / 9.80665
        flux_v += 0.5 * (q1 * v1 + q2 * v2) * dp_pa / 9.80665
    return float(math.hypot(flux_u, flux_v))


def _surface_profile_point_samples(path, locs, start_int, end_int):
    """Small point-only BLH/SP index shared by VC and IVT extraction."""
    samples = {}
    if not path:
        return samples
    with open(path, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            date = int(ec.codes_get(gid, "validityDate"))
            if date > end_int:
                ec.codes_release(gid); break
            if date < start_int:
                ec.codes_release(gid); continue
            short_name = ec.codes_get(gid, "shortName")
            if short_name not in ("blh", "sp"):
                ec.codes_release(gid); continue
            tm = int(ec.codes_get(gid, "validityTime")); key = (date, tm)
            rows = samples.setdefault(key, [dict() for _ in locs])
            for index, loc in enumerate(locs):
                nearest = ec.codes_grib_find_nearest(gid, loc["lat"], loc["lon"])[0]
                rows[index][short_name] = float(nearest["value"])
            ec.codes_release(gid)
    return samples


def extract_profile_derived_points_multi(mylist, locs, var, start_int, end_int):
    """Stream pressure-level profiles once and calculate point VC or IVT."""
    if var not in PROFILE_DERIVED_VARS:
        raise ValueError("Unknown profile-derived variable")
    needed = {"u", "v", "z"} if var == "ventilation_coefficient" else {"u", "v", "q", "r", "t"}
    values = [[] for _ in locs]; times = []; files_used = 0
    humidity_source = set()
    for mon, year in mylist:
        path3d = find_3d(mon, year); path2d = find_2d(mon, year)
        if not path3d or not path2d:
            continue
        files_used += 1
        surface = _surface_profile_point_samples(path2d, locs, start_int, end_int)
        current = None; point_levels = [dict() for _ in locs]

        def finish(key):
            nonlocal point_levels
            if key is None:
                return
            surface_rows = surface.get(key, [dict() for _ in locs])
            timestamp_values = []
            for index in range(len(locs)):
                sfc = surface_rows[index]
                if var == "ventilation_coefficient":
                    value = _profile_ventilation_coefficient(
                        point_levels[index], sfc.get("blh"), sfc.get("sp"))
                else:
                    value = _profile_ivt(point_levels[index], sfc.get("sp"))
                timestamp_values.append(value)
            if any(math.isfinite(value) for value in timestamp_values):
                times.append(stamp_label(key[0], key[1]))
                for index, value in enumerate(timestamp_values):
                    values[index].append(value)
            point_levels = [dict() for _ in locs]

        with open(path3d, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                date = int(ec.codes_get(gid, "validityDate"))
                if date > end_int:
                    ec.codes_release(gid); break
                if date < start_int:
                    ec.codes_release(gid); continue
                tm = int(ec.codes_get(gid, "validityTime")); key = (date, tm)
                if current is None:
                    current = key
                elif key != current:
                    finish(current); current = key
                short_name = ec.codes_get(gid, "shortName")
                level = int(ec.codes_get(gid, "level"))
                if short_name in needed and level >= 300:
                    if short_name in ("q", "r"):
                        humidity_source.add(short_name)
                    for index, loc in enumerate(locs):
                        nearest = ec.codes_grib_find_nearest(gid, loc["lat"], loc["lon"])[0]
                        point_levels[index].setdefault(level, {})[short_name] = float(nearest["value"])
                ec.codes_release(gid)
        finish(current)
    series = [{"val": np.asarray(row, dtype=float)} for row in values]
    source = ("native q" if "q" in humidity_source else
              "RH-derived q" if "r" in humidity_source else "not applicable")
    return times, series, files_used, source


def stability_pblh_diagnostic(times, ri_by_location, blh_times, blh_series,
                              names, shallow_threshold_m=500.0):
    """Joint evidence for a stable, shallow and therefore confined boundary layer."""
    blh_lookup = {stamp: index for index, stamp in enumerate(blh_times)}
    aligned_blh = []
    rows = []
    for index, name in enumerate(names):
        blh_values = np.asarray(blh_series[index]["val"], dtype=float)
        aligned = np.asarray([
            blh_values[blh_lookup[stamp]]
            if stamp in blh_lookup and blh_lookup[stamp] < len(blh_values) else np.nan
            for stamp in times], dtype=float)
        ri = np.asarray(ri_by_location[index], dtype=float)
        valid = np.isfinite(ri) & np.isfinite(aligned)
        stable = valid & (ri >= 0.25)
        shallow = valid & (aligned <= float(shallow_threshold_m))
        confined = stable & shallow
        pearson_r, pearson_p = GEO.pearson_p(ri[valid], aligned[valid])
        if int(valid.sum()) >= 3:
            ri_rank = GEO._rankdata(ri[valid]); blh_rank = GEO._rankdata(aligned[valid])
            spearman_rho, spearman_p = GEO.pearson_p(ri_rank, blh_rank)
        else:
            spearman_rho = spearman_p = float("nan")
        rows.append({
            "location": name,
            "n": int(valid.sum()),
            "ri_mean": float(np.nanmean(ri[valid])) if valid.any() else float("nan"),
            "ri_std": float(np.nanstd(ri[valid], ddof=1)) if valid.sum() > 1 else 0.0,
            "pblh_mean_m": float(np.nanmean(aligned[valid])) if valid.any() else float("nan"),
            "pblh_std_m": float(np.nanstd(aligned[valid], ddof=1)) if valid.sum() > 1 else 0.0,
            "stable_pct": float(100.0 * stable.sum() / valid.sum()) if valid.any() else float("nan"),
            "shallow_pct": float(100.0 * shallow.sum() / valid.sum()) if valid.any() else float("nan"),
            "stable_shallow_pct": float(100.0 * confined.sum() / valid.sum()) if valid.any() else float("nan"),
            "pearson_r": pearson_r, "pearson_p": pearson_p,
            "spearman_rho": spearman_rho, "spearman_p": spearman_p,
        })
        aligned_blh.append(aligned)

    x = np.asarray([np.datetime64(stamp.replace(" ", "T")) for stamp in times])
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 9.0), gridspec_kw={"height_ratios": [1.05, 1]})
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(names))))
    for index, name in enumerate(names):
        ri = np.asarray(ri_by_location[index], dtype=float)
        blh = np.asarray(aligned_blh[index], dtype=float)
        axes[0].scatter(ri, blh, s=22, alpha=.52, color=colors[index], label=name,
                        edgecolors="none")
    axes[0].axvspan(.25, max(.3, axes[0].get_xlim()[1]), color="#c62828", alpha=.055)
    axes[0].axvline(.25, color="#9e2b2b", linestyle="--", linewidth=1.2,
                   label="Stable threshold Ri = 0.25")
    axes[0].axhline(shallow_threshold_m, color="#176b87", linestyle="--", linewidth=1.2,
                   label=f"Shallow PBLH = {shallow_threshold_m:g} m")
    axes[0].set_xlabel("Bulk Richardson number, Ri$_b$ (dimensionless)")
    axes[0].set_ylabel("Boundary-layer height (m)")
    axes[0].set_title("Joint atmospheric-stability and mixing-depth diagnostic", fontweight="bold")
    axes[0].grid(alpha=.2); axes[0].legend(fontsize=8, ncol=min(4, len(names) + 2))

    first_ri = np.asarray(ri_by_location[0], dtype=float)
    first_blh = np.asarray(aligned_blh[0], dtype=float)
    line1 = axes[1].plot(x, first_ri, color="#9e2b2b", lw=1.35, label="Bulk Ri")
    axes[1].axhline(.25, color="#9e2b2b", linestyle=":", linewidth=1)
    axes[1].set_ylabel("Bulk Richardson number", color="#9e2b2b")
    axes[1].set_xlabel("Time (UTC)"); axes[1].grid(alpha=.2)
    twin = axes[1].twinx()
    line2 = twin.plot(x, first_blh, color="#176b87", lw=1.25, alpha=.9, label="PBLH")
    twin.axhline(shallow_threshold_m, color="#176b87", linestyle=":", linewidth=1)
    twin.set_ylabel("Boundary-layer height (m)", color="#176b87")
    axes[1].set_title(f"Paired evolution at {names[0]}", fontweight="bold")
    axes[1].legend(line1 + line2, [line.get_label() for line in line1 + line2],
                   loc="upper left", fontsize=8)
    fig.suptitle("Stable shallow-PBL confinement evidence", fontsize=14,
                 fontweight="bold", color="#0f3b54")
    fig.tight_layout(rect=(0, 0, 1, .965))
    return {"rows": rows, "thresholds": {"stable_ri": .25,
            "shallow_pblh_m": float(shallow_threshold_m)},
            "times": times, "ri_by_location": ri_by_location,
            "pblh_by_location": aligned_blh, "png": _png(fig)}


def _surface_pressure_samples(path, start_int, end_int, sample_time=1200):
    """Read only daily surface-pressure fields required by 3-D domain stability."""
    out = {}
    if not path:
        return out
    with open(path, "rb") as fh:
        while True:
            gid = ec.codes_grib_new_from_file(fh)
            if gid is None:
                break
            d = int(ec.codes_get(gid, "validityDate"))
            if d > end_int:
                ec.codes_release(gid); break
            tm = int(ec.codes_get(gid, "validityTime"))
            sn = ec.codes_get(gid, "shortName")
            if d >= start_int and tm == int(sample_time) and sn == "sp":
                Ni = int(ec.codes_get(gid, "Ni")); Nj = int(ec.codes_get(gid, "Nj"))
                out[(d, tm)] = np.asarray(ec.codes_get_values(gid), dtype=np.float32).reshape(Nj, Ni)
            ec.codes_release(gid)
    return out


def _stability_domain_field(fields, surface_pressure, var):
    """Vectorised lapse-rate or Bulk-Ri field from one timestamp's level arrays."""
    needed = ("t", "z", "u", "v") if var == "bulk_ri" else ("t", "z")
    levels = sorted((p for p, vals in fields.items()
                     if all(sn in vals for sn in needed)), reverse=True)
    if len(levels) < 2:
        return None
    temp = np.stack([fields[p]["t"] for p in levels]).astype(np.float32, copy=False)
    hgt = np.stack([fields[p]["z"] for p in levels]).astype(np.float32, copy=False) / np.float32(9.80665)
    valid = np.isfinite(temp) & np.isfinite(hgt)
    pressure = np.asarray(levels, dtype=np.float32)
    if surface_pressure is not None and np.shape(surface_pressure) == np.shape(temp[0]):
        sp = np.asarray(surface_pressure, dtype=np.float32)
        if np.nanmedian(sp) > 2000:
            sp = sp / np.float32(100.0)
        valid &= pressure[:, None, None] <= sp[None] + np.float32(1.0)
    has_lower = np.any(valid, axis=0)
    lower_idx = np.argmax(valid, axis=0)
    lower_z = np.take_along_axis(hgt, lower_idx[None], axis=0)[0]
    target_dz = np.float32(1000.0 if var == "bulk_ri" else 1500.0)
    top_valid = valid & (hgt >= lower_z[None] + np.float32(50.0))
    has_top = np.any(top_valid, axis=0)
    top_idx = np.argmin(np.where(top_valid,
                                 np.abs(hgt - (lower_z[None] + target_dz)), np.inf), axis=0)

    def take(arr):
        return np.take_along_axis(arr, top_idx[None], axis=0)[0]

    lower_t = np.take_along_axis(temp, lower_idx[None], axis=0)[0]
    top_t = take(temp); top_z = take(hgt); dz = top_z - lower_z
    good = has_lower & has_top & np.isfinite(dz) & (dz >= 50.0)
    result = np.full(lower_z.shape, np.nan, dtype=np.float32)
    if var == "lapse_rate":
        result[good] = (lower_t[good] - top_t[good]) / (dz[good] / np.float32(1000.0))
        return result
    uwnd = np.stack([fields[p]["u"] for p in levels]).astype(np.float32, copy=False)
    vwnd = np.stack([fields[p]["v"] for p in levels]).astype(np.float32, copy=False)
    lower_u = np.take_along_axis(uwnd, lower_idx[None], axis=0)[0]
    lower_v = np.take_along_axis(vwnd, lower_idx[None], axis=0)[0]
    top_u = take(uwnd); top_v = take(vwnd)
    lower_p = pressure[lower_idx]; top_p = pressure[top_idx]
    lower_theta = lower_t * np.power(np.float32(1000.0) / lower_p, np.float32(0.2854))
    top_theta = top_t * np.power(np.float32(1000.0) / top_p, np.float32(0.2854))
    theta_mean = np.float32(0.5) * (lower_theta + top_theta)
    shear2 = (top_u - lower_u) ** 2 + (top_v - lower_v) ** 2
    good &= np.isfinite(theta_mean) & (theta_mean > 0) & np.isfinite(shear2) & (shear2 >= 1e-4)
    result[good] = (np.float32(9.80665) * dz[good] *
                    (top_theta[good] - lower_theta[good]) /
                    (theta_mean[good] * shear2[good]))
    return result


def extract_stability_points_multi(mylist, locs, var, start_int, end_int,
                                   include_domain=False, sample_time=1200):
    """Stream 3-D GRIB once/month for point stability and optional daily domain stats."""
    if var not in STABILITY_POINT_VARS:
        raise ValueError("Unknown stability variable")
    need = {"t", "z", "u", "v"} if var == "bulk_ri" else {"t", "z"}
    values = [[] for _ in locs]; times = []
    domain_times = []; domain_series = []; domain_groups = {}
    files_used = 0

    for mon, year in mylist:
        path3d = find_3d(mon, year)
        if not path3d:
            continue
        files_used += 1
        sp_samples = (_surface_pressure_samples(find_2d(mon, year), start_int, end_int,
                                                sample_time) if include_domain else {})
        current = None
        point_levels = [dict() for _ in locs]
        domain_fields = {}
        domain_grid = None

        def finish(key):
            nonlocal point_levels, domain_fields, domain_grid
            if key is None:
                return
            times.append(stamp_label(key[0], key[1]))
            for i, loc in enumerate(locs):
                levs = []
                for p, rec in point_levels[i].items():
                    if all(sn in rec for sn in need):
                        h = rec["z"] / 9.80665
                        # Location elevation is MSL; discard below-ground pressure levels.
                        if h + 50.0 < float(loc.get("elev", 0.0) or 0.0):
                            continue
                        row = {"PRES": p, "HGTS": h, "TEMP": rec["t"],
                               "TPOT": rec["t"] * (1000.0 / p) ** 0.2857,
                               "UWND": rec.get("u", 0.0), "VWND": rec.get("v", 0.0)}
                        levs.append(row)
                levs.sort(key=lambda x: x["HGTS"])
                val = bulk_richardson(levs)[0] if var == "bulk_ri" else env_lapse_rate(levs)[0]
                values[i].append(np.nan if val is None else float(val))
            if include_domain and key[1] == int(sample_time) and domain_fields:
                field = _stability_domain_field(domain_fields, sp_samples.get(key), var)
                if field is not None:
                    domain_times.append(stamp_label(key[0], key[1]))
                    domain_series.append(float(np.nanmean(field)))
                    _accumulate_domain_grid(domain_groups, field, domain_grid)
            point_levels = [dict() for _ in locs]
            domain_fields = {}
            domain_grid = None

        with open(path3d, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                d = int(ec.codes_get(gid, "validityDate"))
                if d > end_int:
                    ec.codes_release(gid); break
                if d < start_int:
                    ec.codes_release(gid); continue
                tm = int(ec.codes_get(gid, "validityTime")); key = (d, tm)
                if current is None:
                    current = key
                elif key != current:
                    finish(current); current = key
                sn = ec.codes_get(gid, "shortName")
                level = int(ec.codes_get(gid, "level"))
                if sn in need and level >= 700:
                    for i, loc in enumerate(locs):
                        val = ec.codes_grib_find_nearest(gid, loc["lat"], loc["lon"])[0]["value"]
                        point_levels[i].setdefault(level, {})[sn] = float(val)
                    if include_domain and tm == int(sample_time):
                        Ni = int(ec.codes_get(gid, "Ni")); Nj = int(ec.codes_get(gid, "Nj"))
                        arr = np.asarray(ec.codes_get_values(gid), dtype=np.float32).reshape(Nj, Ni)
                        if domain_grid is None:
                            domain_grid = _domain_grid_descriptor(gid)
                        domain_fields.setdefault(level, {})[sn] = arr
                ec.codes_release(gid)
        finish(current)

    series = [{"val": np.asarray(v, dtype=float)} for v in values]
    mean_field = _common_overlap_domain_mean(domain_groups)
    domain = {"times": domain_times, "series": np.asarray(domain_series, float),
              "mean_field": mean_field}
    return times, series, domain, files_used


def read_domain_series_multi(mylist, var, start_int, end_int, sample_time=1200):
    """Statistik ruang domain merentas banyak bulan; sampel 1 medan/hari (12Z)
    supaya tempoh panjang (tahun) kekal praktikal."""
    cfg = POINT_CONFIG[var]; is_wind = cfg["kind"] == "windrose"
    need = ["10u", "10v"] if is_wind else [cfg["sn"]]
    scale = cfg["scale"]; offset = cfg["offset"]
    domain_groups = {}; times = []; series = []; buf = {}
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        with open(path, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > end_int:
                    ec.codes_release(gid); break
                t = ec.codes_get(gid, "validityTime")
                if d < start_int or t != sample_time:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn not in need:
                    ec.codes_release(gid); continue
                Ni = ec.codes_get(gid, "Ni"); Nj = ec.codes_get(gid, "Nj")
                field = ec.codes_get_values(gid).reshape(Nj, Ni)
                descriptor = _domain_grid_descriptor(gid)
                ec.codes_release(gid)
                stamp = stamp_label(d, t)
                if is_wind:
                    buf.setdefault(stamp, {})[sn] = (field, descriptor)
                    if "10u" in buf[stamp] and "10v" in buf[stamp]:
                        u_field, u_grid = buf[stamp]["10u"]
                        v_field, v_grid = buf[stamp]["10v"]
                        del buf[stamp]
                        if u_grid["key"] != v_grid["key"]:
                            continue
                        fld = np.sqrt(u_field**2 + v_field**2)
                        descriptor = u_grid
                    else:
                        continue
                else:
                    fld = field * scale + offset
                times.append(stamp); series.append(float(np.nanmean(fld)))
                _accumulate_domain_grid(domain_groups, fld, descriptor)
    mean_field = _common_overlap_domain_mean(domain_groups)
    return times, np.array(series), mean_field


def read_domain_circular_multi(mylist, start_int, end_int, sample_time=1200):
    """Circular mean & R arah angin domain merentas banyak bulan (sampel harian)."""
    import math as _m
    sum_sin = 0.0; sum_cos = 0.0; n = 0; buf = {}
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        with open(path, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > end_int:
                    ec.codes_release(gid); break
                t = ec.codes_get(gid, "validityTime")
                if d < start_int or t != sample_time:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn not in ("10u", "10v"):
                    ec.codes_release(gid); continue
                Ni = ec.codes_get(gid, "Ni"); Nj = ec.codes_get(gid, "Nj")
                field = ec.codes_get_values(gid).reshape(Nj, Ni)
                ec.codes_release(gid)
                stamp = stamp_label(d, t)
                b = buf.setdefault(stamp, {}); b[sn] = field
                if "10u" in b and "10v" in b:
                    u = b["10u"]; v = b["10v"]; del buf[stamp]
                    wdir = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
                    th = np.deg2rad(wdir); fin = np.isfinite(th)
                    sum_sin += float(np.sum(np.sin(th[fin])))
                    sum_cos += float(np.sum(np.cos(th[fin])))
                    n += int(fin.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    C = sum_cos / n; S = sum_sin / n
    return round((_m.degrees(_m.atan2(S, C)) + 360.0) % 360.0, 2), round(_m.hypot(C, S), 4), n


def extract_points_auto(month, year, locs, var, start_date, days):
    """Sedar-elevasi: guna 3D pada aras pressure jika variable ada dalam 3D &
    fail 3D wujud; jika tidak (zust, tp, blh, msl, sp) -> terus guna 2D.
    Untuk tempoh >1 bulan -> baca merentas banyak fail (2D permukaan).
    Pulangkan (times, series, source, levels)."""
    mylist, start_int, end_int = months_in_range(start_date, days)
    if var in PROFILE_DERIVED_VARS:
        if any(find_3d(mon, yr) is None or find_2d(mon, yr) is None
               for mon, yr in mylist):
            return [], [], "missing 2-D/3-D monthly file", None
        times, series, nfiles, humidity_source = extract_profile_derived_points_multi(
            mylist, locs, var, start_int, end_int)
        return (times, series,
                f"ERA5 2-D + 3-D profile diagnostic ({nfiles} monthly file(s); "
                f"humidity: {humidity_source})", None)
    if var in STABILITY_POINT_VARS:
        if any(find_3d(mon, yr) is None for mon, yr in mylist):
            return [], [], "missing 3-D monthly file", None
        times, series, _domain, nfiles = extract_stability_points_multi(
            mylist, locs, var, start_int, end_int, include_domain=False)
        return times, series, f"3D stability ({nfiles} monthly file(s))", None
    if len(mylist) > 1:
        times, series = extract_points_multi(mylist, locs, var, start_int, end_int)
        return times, series, f"2D multi-month ({len(mylist)} files)", None
    if var in VAR_3D:
        path3d = find_3d(month, year)
        if path3d:
            times, series, lev = extract_points_3d(path3d, locs, var, start_date, days)
            if times:
                return times, series, "3D", lev
    path2d = find_2d(month, year)
    if not path2d:
        return [], [], "none", None
    times, series = extract_points(path2d, locs, var, start_date, days)
    return times, series, "2D", None


# Siberian-High climatological centre (winter-monsoon pressure source) & equatorial reference
SIBERIAN_HIGH = (50.0, 100.0)     # lat, lon
EQUATOR_REF = (0.0, 100.0)


def siberian_high_gradient(month, year, start_date, days,
                           sh_lat=50.0, sh_lon=100.0, eq_lat=0.0, eq_lon=100.0):
    """Quantify the sea-level pressure gradient that drives the winter monsoon: mean MSLP
    at the Siberian-High centre vs an equatorial point, and a simple pressure-gradient
    force PGF = (1/rho)*dP/dx over the great-circle distance between them. Uses the same
    period picked in Section 1."""
    locs = [{"name": "Siberian High", "lat": float(sh_lat), "lon": float(sh_lon)},
            {"name": "Equator", "lat": float(eq_lat), "lon": float(eq_lon)}]
    with _LOCK:
        times, series, source, _lev = extract_points_auto(month, year, locs, "msl",
                                                           start_date, days)
    if not times or len(series) < 2:
        return {"error": f"No MSLP data for {month} {year} at this period."}
    sh_a = np.array([float(v) for v in series[0]["val"]], dtype=float)
    eq_a = np.array([float(v) for v in series[1]["val"]], dtype=float)
    sh_a, sh_out = filter_weather_outliers(sh_a, "msl")
    eq_a, eq_out = filter_weather_outliers(eq_a, "msl")
    if not (np.isfinite(sh_a) & np.isfinite(eq_a)).any():
        return {"error": "MSLP series is empty at these points."}
    mean_sh = float(np.nanmean(sh_a)); mean_eq = float(np.nanmean(eq_a))
    dP = mean_sh - mean_eq                                  # hPa (SH minus equator)
    dist_km = RD.haversine_km(sh_lat, sh_lon, eq_lat, eq_lon)
    dP_pa = dP * 100.0; dist_m = max(dist_km * 1000.0, 1.0)
    rho = 1.225                                            # kg/m3 sea-level air density
    pgf = dP_pa / dist_m                                    # Pa/m = N/m3 (force per volume)
    accel = pgf / rho                                       # m/s2 (per unit mass)
    f_cor = 2 * 7.292e-5 * math.sin(math.radians((abs(sh_lat) + abs(eq_lat)) / 2.0 + 1e-6))
    v_geo = abs(accel / f_cor) if abs(f_cor) > 1e-9 else None   # implied geostrophic wind
    meta = {"dP_mean": round(dP, 2), "dist_km": round(dist_km, 0), "pgf": pgf, "accel": accel}
    png = RD.plot_pressure_gradient(times, sh_a.tolist(), eq_a.tolist(), meta=meta)
    return {"ok": True, "n_times": len(times), "source": source,
            "outliers_removed": int(sh_out.sum() + eq_out.sum()),
            "sh": {"lat": sh_lat, "lon": sh_lon, "mean_mslp": round(mean_sh, 1),
                   "max_mslp": round(float(np.nanmax(sh_a)), 1)},
            "eq": {"lat": eq_lat, "lon": eq_lon, "mean_mslp": round(mean_eq, 1),
                   "min_mslp": round(float(np.nanmin(eq_a)), 1)},
            "dP_hpa": round(dP, 2),
            "dP_max": round(float(np.nanmax(sh_a - eq_a)), 2),
            "dist_km": round(dist_km, 0),
            "pgf_pa_per_m": pgf, "accel_ms2": accel,
            "v_geostrophic_ms": (round(v_geo, 1) if v_geo is not None else None),
            "fig": "data:image/png;base64," + base64.b64encode(png).decode()}


_MPW_CACHE = {}
_SCS_CACHE = {}
_PPI_CACHE = {}
_RAIN_RATIO_CACHE = {}


def _figure_text(value, default="", limit=180):
    """Keep user-defined publication labels printable and filename-safe in plots."""
    text = re.sub(r"[\x00-\x1f]+", " ", str(value or "")).strip()
    return (text[:limit] if text else default)


def _series_value(s, var):
    if "val" in s:
        return s["val"]
    if var == "wdir" and "wdir" in s:
        return s["wdir"]
    return s.get("wspd")


def multipoint_weather(month, year, start_date, days, var, points,
                       fig_title=None, x_label=None, y_label=None):
    """Time series of ANY point weather variable at SEVERAL points (one line each) for
    comparison, over the Section-1 period. When the variable is MSLP and >=2 points are
    given, it also returns the pressure-gradient force between the first two points
    (Siberian High -> Equator by default)."""
    if var not in POINT_CONFIG:
        var = "msl"
    cfg = POINT_CONFIG[var]
    locs = []
    for i, p in enumerate(points or []):
        try:
            locs.append({"name": (p.get("name") or f"P{i+1}"),
                         "lat": float(p["lat"]), "lon": float(p["lon"])})
        except (KeyError, TypeError, ValueError):
            continue
    if not locs:
        return {"error": "Add at least one point (lat, lon)."}
    with _LOCK:
        times, series, source, _lev = extract_points_auto(month, year, locs, var, start_date, days)
    if not times or not series:
        return {"error": f"No {cfg['label']} data for {month} {year} at this period."}
    arrays = []; raw_arrays = []
    outlier_counts = []
    for s in series:
        v = _series_value(s, var)
        if var == "wdir":
            cleaned = np.asarray(v, dtype=float)
            rejected = np.zeros(cleaned.shape, dtype=bool)
        else:
            cleaned, rejected = filter_weather_outliers(v, var)
        raw_arrays.append(np.asarray(v, dtype=float).tolist())
        arrays.append(cleaned.tolist())
        outlier_counts.append(int(rejected.sum()))
    labels = [l["name"] for l in locs]
    means = [round(float(np.nanmean(np.array(a))), 3) if len(a) else None for a in arrays]
    pgf = None; dP_pair = None; pgf_meta = None
    if var == "msl" and len(locs) >= 2:
        dP = (means[0] or 0.0) - (means[1] or 0.0)                # hPa
        dist_km = RD.haversine_km(locs[0]["lat"], locs[0]["lon"], locs[1]["lat"], locs[1]["lon"])
        dP_pa = dP * 100.0; dist_m = max(dist_km * 1000.0, 1.0); rho = 1.225
        pgfv = dP_pa / dist_m; accel = pgfv / rho
        f_cor = 2 * 7.292e-5 * math.sin(math.radians((abs(locs[0]["lat"]) + abs(locs[1]["lat"])) / 2 + 1e-6))
        vgeo = abs(accel / f_cor) if abs(f_cor) > 1e-9 else None
        pgf = {"pair": [labels[0], labels[1]], "dP_hpa": round(dP, 2),
               "dist_km": round(dist_km, 0), "pgf_pa_per_m": pgfv, "accel_ms2": accel,
               "v_geostrophic_ms": (round(vgeo, 1) if vgeo is not None else None)}
        dP_pair = (0, 1)
        pgf_meta = {"dP_mean": round(dP, 2), "dist_km": round(dist_km, 0),
                    "pgf": pgfv, "accel": accel}
    png = RD.plot_multipoint(times, labels, arrays, cfg["label"], unit=cfg.get("unit", ""),
                             dP_pair=dP_pair, pgf_meta=pgf_meta,
                             title=_figure_text(fig_title, ""),
                             xlabel=_figure_text(x_label, "Time (UTC)"),
                             ylabel_override=_figure_text(y_label, ""))
    _MPW_CACHE["last"] = {"times": times, "labels": labels, "arrays": arrays,
                          "raw_arrays": raw_arrays, "outliers_by_location": outlier_counts,
                          "var": var, "label": cfg["label"], "unit": cfg.get("unit", ""),
                          "pgf": pgf, "png": png,
                          "tag": f"{var}_{month}{year}_{start_date}_{days}d"}
    return {"ok": True, "var": var, "label": cfg["label"], "unit": cfg.get("unit", ""),
            "source": source, "labels": labels, "means": means, "n_times": len(times),
            "outliers_removed": int(sum(outlier_counts)),
            "outliers_by_location": outlier_counts,
            "pgf": pgf, "fig": "data:image/png;base64," + base64.b64encode(png).decode()}


# Default South-China-Sea transport corridor box (lat_min, lat_max, lon_min, lon_max)
SCS_CORRIDOR = (3.0, 18.0, 106.0, 118.0)
_SEASON_ORDER = ["NEM", "IM1", "SWM", "IM2"]


def _season_for_date(date_value):
    """Return the study season using its exact, day-level boundaries.

    The former month-only lookup incorrectly assigned 1--26 March to IM1,
    15--31 May to IM1, 25--30 September to SWM, and 1--9 November to NEM.
    Keeping this classification in one helper also ensures that the corridor
    PI, pressure--PI and rainfall-ratio analyses use identical seasons.
    """
    date_value = int(date_value)
    month_day = ((date_value // 100) % 100) * 100 + date_value % 100
    if month_day >= 1110 or month_day <= 326:
        return "NEM"
    if month_day <= 514:
        return "IM1"
    if month_day <= 924:
        return "SWM"
    return "IM2"


def scs_wind_box_series(month, year, start_date, days, box):
    """Per-timestamp box-AVERAGED 10 m wind (u, v) over the corridor box, across the
    Section-1 period (reads every monthly 2D file it spans). Returns (dates, u, v)."""
    la0, la1, lo0, lo1 = box
    mylist, si, ei = months_in_range(start_date, days)
    us = {}; vs = {}
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        lats = lons = None; latm = lonm = None
        with open(path, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
                if start_date and d > ei:
                    ec.codes_release(gid); break
                if start_date and d < si:
                    ec.codes_release(gid); continue
                sn = ec.codes_get(gid, "shortName")
                if sn in ("10u", "10v"):
                    if lats is None:
                        lats, lons, Ni, Nj = grid_axes(gid)
                        latm = (lats >= la0) & (lats <= la1)
                        lonm = (lons >= lo0) & (lons <= lo1)
                    else:
                        Ni = len(lons); Nj = len(lats)
                    arr = ec.codes_get_values(gid).reshape(Nj, Ni)
                    if latm is not None and latm.any() and lonm.any():
                        sub = arr[np.ix_(latm, lonm)]
                        avg = float(np.nanmean(sub)) if sub.size else float("nan")
                    else:
                        avg = float("nan")
                    (us if sn == "10u" else vs)[(d, t)] = avg
                ec.codes_release(gid)
    keys = sorted(set(us) & set(vs))
    dates = [k[0] for k in keys]
    return dates, [us[k] for k in keys], [vs[k] for k in keys]


SCS_DIRECTION_MIN_MS = 1.0
SCS_DOMINANT_PI_MIN = 0.85


def _finalize_scs_persistence(acc, dominant_threshold=SCS_DOMINANT_PI_MIN):
    """Return conservative spatial-temporal directional-persistence metrics.

    C is Singer's speed-weighted wind constancy (resultant vector / scalar speed).
    R is the area-weighted circular mean resultant length of the unit wind vectors.
    Their product is deliberately conservative: a score near one requires agreement
    in both transport-weighted velocity and the directions of individual grid cells.
    """
    wa = float(acc.get("w_all", 0.0))
    wd = float(acc.get("w_dir", 0.0))
    scalar_sum = float(acc.get("sum_speed", 0.0))
    if wa <= 0.0 or wd <= 0.0 or scalar_sum <= 1e-12:
        return None
    sum_u = float(acc.get("sum_u", 0.0)); sum_v = float(acc.get("sum_v", 0.0))
    vector_mean = math.hypot(sum_u, sum_v) / wa
    scalar_mean = scalar_sum / wa
    constancy = min(1.0, math.hypot(sum_u, sum_v) / scalar_sum)
    dir_u = float(acc.get("sum_dir_u", 0.0)); dir_v = float(acc.get("sum_dir_v", 0.0))
    resultant_r = min(1.0, math.hypot(dir_u, dir_v) / wd)
    strict_pi = min(1.0, constancy * resultant_r)
    circular_std = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(resultant_r, 1e-12)))))
    raw_from_dir = (270.0 - math.degrees(math.atan2(dir_v, dir_u))) % 360.0
    has_dominant = bool(strict_pi >= float(dominant_threshold))
    return {
        "n": int(acc.get("n_times", 0)),
        "n_vectors": int(acc.get("n_vectors", 0)),
        "n_direction": int(acc.get("n_direction", 0)),
        "scalar": round(scalar_mean, 2),
        "vector": round(vector_mean, 2),
        "constancy": round(constancy, 3),
        "resultant_r": round(resultant_r, 3),
        "pi": round(strict_pi, 3),
        "circular_std_deg": round(circular_std, 1),
        "dominant": has_dominant,
        "dominant_deg": round(raw_from_dir, 1) if has_dominant else None,
        "from_dir": round(raw_from_dir, 1) if has_dominant else None,
        "compass": _compass16(raw_from_dir) if has_dominant else "NA",
    }


def _scs_spatiotemporal_wind_stats(month, year, start_date, days, box,
                                    direction_min_ms=SCS_DIRECTION_MIN_MS,
                                    collect_timeline=False):
    """Stream area-weighted 10 m wind statistics over every grid cell and time.

    The former implementation averaged the box first and therefore discarded spatial
    directional disagreement. This accumulator retains that disagreement without
    storing the potentially large grid x time cube in memory.
    """
    la0, la1, lo0, lo1 = box
    mylist, si, ei = months_in_range(start_date, days)
    stats = {s: {"n_times": 0, "n_vectors": 0, "n_direction": 0,
                 "w_all": 0.0, "sum_u": 0.0, "sum_v": 0.0, "sum_speed": 0.0,
                 "w_dir": 0.0, "sum_dir_u": 0.0, "sum_dir_v": 0.0}
             for s in _SEASON_ORDER}
    timeline = []
    for mon, yr in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        lats = lons = None; latm = lonm = None; area_w = None
        pending = {}
        with open(path, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
                    if start_date and d > ei:
                        break
                    if start_date and d < si:
                        continue
                    sn = ec.codes_get(gid, "shortName")
                    if sn not in ("10u", "10v"):
                        continue
                    if lats is None:
                        lats, lons, Ni, Nj = grid_axes(gid)
                        latm = (lats >= la0) & (lats <= la1)
                        lonm = (lons >= lo0) & (lons <= lo1)
                        if not latm.any() or not lonm.any():
                            return (stats, timeline) if collect_timeline else stats
                        # Regular lat/lon grid-cell area is proportional to cos(latitude).
                        area_w = np.broadcast_to(
                            np.cos(np.deg2rad(lats[latm]))[:, None],
                            (int(latm.sum()), int(lonm.sum()))).astype(float)
                    else:
                        Ni = len(lons); Nj = len(lats)
                    arr = ec.codes_get_values(gid).reshape(Nj, Ni)
                    sub = np.asarray(arr[np.ix_(latm, lonm)], dtype=float)
                    key = (int(d), int(t))
                    pending.setdefault(key, {})[sn] = sub
                    pair = pending[key]
                    if "10u" not in pair or "10v" not in pair:
                        continue
                    us = pair["10u"]; vs = pair["10v"]
                    pending.pop(key, None)
                    speed = np.hypot(us, vs)
                    valid = np.isfinite(us) & np.isfinite(vs) & np.isfinite(speed) & np.isfinite(area_w)
                    if not np.any(valid):
                        continue
                    season = _season_for_date(d)
                    a = stats[season]
                    w = area_w[valid]
                    a["n_times"] += 1; a["n_vectors"] += int(valid.sum())
                    a["w_all"] += float(np.sum(w))
                    a["sum_u"] += float(np.sum(w * us[valid]))
                    a["sum_v"] += float(np.sum(w * vs[valid]))
                    a["sum_speed"] += float(np.sum(w * speed[valid]))
                    directional = valid & (speed >= float(direction_min_ms))
                    if np.any(directional):
                        wd = area_w[directional]; sd = speed[directional]
                        a["n_direction"] += int(directional.sum())
                        a["w_dir"] += float(np.sum(wd))
                        a["sum_dir_u"] += float(np.sum(wd * us[directional] / sd))
                        a["sum_dir_v"] += float(np.sum(wd * vs[directional] / sd))
                    if collect_timeline:
                        # Apply exactly the same strict C x R diagnostic to the
                        # complete corridor grid at this timestamp.  Keeping only
                        # the small finalized record avoids retaining a grid-time
                        # cube in memory for long Section-1 periods.
                        instant = {
                            "n_times": 1, "n_vectors": int(valid.sum()),
                            "n_direction": int(directional.sum()),
                            "w_all": float(np.sum(w)),
                            "sum_u": float(np.sum(w * us[valid])),
                            "sum_v": float(np.sum(w * vs[valid])),
                            "sum_speed": float(np.sum(w * speed[valid])),
                            "w_dir": 0.0, "sum_dir_u": 0.0, "sum_dir_v": 0.0,
                        }
                        if np.any(directional):
                            instant["w_dir"] = float(np.sum(wd))
                            instant["sum_dir_u"] = float(np.sum(wd * us[directional] / sd))
                            instant["sum_dir_v"] = float(np.sum(wd * vs[directional] / sd))
                        point = _finalize_scs_persistence(instant)
                        if point is not None:
                            point.update({"date": int(d), "time": int(t), "season": season})
                            timeline.append(point)
                finally:
                    ec.codes_release(gid)
    if collect_timeline:
        timeline.sort(key=lambda r: (r["date"], r["time"]))
        return stats, timeline
    return stats


def scs_persistence_index(month, year, start_date, days, box=SCS_CORRIDOR,
                          corridor_name="South China Sea", fig_title=None,
                          x_label=None, y_label=None):
    """Strict area-weighted persistence over every selected corridor grid cell."""
    stats, timeline = _scs_spatiotemporal_wind_stats(
        month, year, start_date, days, box, collect_timeline=True)
    rows = []
    for s in _SEASON_ORDER:
        result = _finalize_scs_persistence(stats[s])
        if result is None or result["n"] == 0:
            continue
        result["season"] = s
        rows.append(result)
    if not rows:
        return {"error": "No valid wind samples in the corridor box."}
    corridor_name = _figure_text(corridor_name, "Selected corridor", 80)
    box_label = (f"{corridor_name}: {box[0]:g}–{box[1]:g}°N, "
                 f"{box[2]:g}–{box[3]:g}°E")
    title = _figure_text(fig_title, "Regional wind Persistence Index")
    xlabel = _figure_text(x_label, "")
    ylabel = _figure_text(y_label, "Dimensionless persistence diagnostic")
    png = RD.plot_persistence_index(rows, box_label=box_label, title=title,
                                    xlabel=xlabel, ylabel=ylabel)
    time_png = RD.plot_persistence_timeseries(
        timeline, box_label=box_label, threshold=SCS_DOMINANT_PI_MIN,
        title=title + " through time", xlabel=xlabel, ylabel=ylabel)
    result = {"ok": True, "rows": rows, "n_times": sum(r["n"] for r in rows),
            "timeline": timeline, "n_timeline": len(timeline),
            "dominant_threshold": SCS_DOMINANT_PI_MIN,
            "direction_min_ms": SCS_DIRECTION_MIN_MS, "box": list(box),
            "box_label": box_label, "corridor_name": corridor_name,
            "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
            "time_fig": ("data:image/png;base64," + base64.b64encode(time_png).decode()
                         if time_png else None)}
    _SCS_CACHE["last"] = {"result": result, "png": png, "time_png": time_png,
                          "tag": f"{month}{year}_{start_date}_{days}d"}
    return result


def _two_domain_mslp_series(month, year, start_date, days, domains):
    """Read both area-weighted MSLP domains in one pass through each ERA5 file."""
    mylist, start_int, end_int = months_in_range(start_date, days)
    values = {}; domain_counts = [0, 0]
    masks = None; weights = None
    for mon, yr in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        file_masks = None; file_weights = None
        with open(path, "rb") as fh:
            while True:
                gid = ec.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                try:
                    date_value = int(ec.codes_get(gid, "validityDate"))
                    time_value = int(ec.codes_get(gid, "validityTime"))
                    if date_value > end_int:
                        break
                    if date_value < start_int:
                        continue
                    if str(ec.codes_get(gid, "shortName")) != "msl":
                        continue
                    if file_masks is None:
                        latitudes, longitudes, ni, nj = grid_axes(gid)
                        file_masks = []
                        file_weights = []
                        for domain in domains:
                            lat_mask = ((latitudes >= domain["lat0"]) &
                                        (latitudes <= domain["lat1"]))
                            if domain["lon0"] <= domain["lon1"]:
                                lon_mask = ((longitudes >= domain["lon0"]) &
                                            (longitudes <= domain["lon1"]))
                            else:  # a domain crossing the 0/360-degree meridian
                                lon_mask = ((longitudes >= domain["lon0"]) |
                                            (longitudes <= domain["lon1"]))
                            file_masks.append((lat_mask, lon_mask))
                            cell_weights = np.broadcast_to(
                                np.cos(np.deg2rad(latitudes[lat_mask]))[:, None],
                                (int(lat_mask.sum()), int(lon_mask.sum()))).astype(float)
                            file_weights.append(cell_weights)
                        if masks is None:
                            masks, weights = file_masks, file_weights
                            domain_counts = [int(np.size(w)) for w in file_weights]
                    else:
                        ni = len(longitudes); nj = len(latitudes)
                    field = np.asarray(ec.codes_get_values(gid), dtype=float).reshape(nj, ni)
                    row = []
                    for (lat_mask, lon_mask), cell_weights in zip(file_masks, file_weights):
                        if not lat_mask.any() or not lon_mask.any():
                            row.append(float("nan")); continue
                        subset = field[np.ix_(lat_mask, lon_mask)]
                        valid = np.isfinite(subset) & np.isfinite(cell_weights)
                        if not np.any(valid):
                            row.append(float("nan")); continue
                        mean_pa = float(np.sum(subset[valid] * cell_weights[valid]) /
                                        np.sum(cell_weights[valid]))
                        row.append(mean_pa / 100.0)  # Pa -> hPa
                    values[(date_value, time_value)] = row
                finally:
                    ec.codes_release(gid)
    keys = sorted(values)
    arrays = [np.asarray([values[key][i] for key in keys], dtype=float)
              for i in range(2)]
    return keys, arrays, domain_counts


def _pressure_pi_relationship_stats(x, y, label, key, unit):
    """Correlation/regression with lag-1 effective-sample-size inference."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y); x = x[valid]; y = y[valid]
    result = _correlation_pair_stats(x, y)
    result.update({"key": key, "label": label, "unit": unit})
    n = len(x); effective_n = float(n)
    adjusted_p = None
    if n >= 4 and result.get("r") is not None:
        def lag1(values):
            if len(values) < 3 or np.ptp(values[:-1]) == 0 or np.ptp(values[1:]) == 0:
                return 0.0
            value = float(np.corrcoef(values[:-1], values[1:])[0, 1])
            return value if np.isfinite(value) else 0.0
        product = lag1(x) * lag1(y)
        effective_n = min(float(n), max(3.0, n * (1.0 - product) / max(1.0 + product, 1e-9)))
        r_value = max(min(float(result["r"]), 0.999999999), -0.999999999)
        statistic = abs(r_value) * math.sqrt(max(effective_n - 2.0, 1e-9) /
                                              max(1.0 - r_value * r_value, 1e-12))
        try:
            from scipy.stats import t as student_t
            adjusted_p = float(2.0 * student_t.sf(statistic, df=effective_n - 2.0))
        except Exception:
            adjusted_p = float(math.erfc(statistic / math.sqrt(2.0)))
    if n >= 2 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        predicted = slope * x + intercept
        result["slope"] = float(slope)
        result["intercept"] = float(intercept)
        result["rmse"] = float(np.sqrt(np.mean((y - predicted) ** 2)))
    else:
        result.update({"slope": None, "intercept": None, "rmse": None})
    result["effective_n"] = effective_n
    result["autocorrelation_adjusted_p"] = adjusted_p
    result["autocorrelation_adjusted_p_text"] = _p_value_text(
        adjusted_p, math.log10(adjusted_p) if adjusted_p and adjusted_p > 0 else None)
    return result


def pressure_pi_correlation(month, year, start_date, days, domains,
                            corridor=SCS_CORRIDOR, corridor_name="South China Sea",
                            fig_title=None, x_label=None, y_label=None):
    """Relate two area-mean MSLP domains to timestamp-level strict corridor PI."""
    if not isinstance(domains, list) or len(domains) != 2:
        return {"error": "Exactly two pressure domains are required."}
    clean_domains = []
    try:
        for index, raw in enumerate(domains):
            lat0, lat1 = sorted((float(raw["lat0"]), float(raw["lat1"])))
            lon0, lon1 = float(raw["lon0"]), float(raw["lon1"])
            if not (-90 <= lat0 < lat1 <= 90 and -180 <= lon0 <= 360 and
                    -180 <= lon1 <= 360):
                raise ValueError
            clean_domains.append({"name": str(raw.get("name") or f"Domain {index + 1}")[:80],
                                  "lat0": lat0, "lat1": lat1,
                                  "lon0": lon0, "lon1": lon1})
    except (KeyError, TypeError, ValueError):
        return {"error": "Domain coordinates are invalid."}
    stats, timeline = _scs_spatiotemporal_wind_stats(
        month, year, start_date, days, corridor, collect_timeline=True)
    keys, pressure, cell_counts = _two_domain_mslp_series(
        month, year, start_date, days, clean_domains)
    if not timeline or not keys or any(count == 0 for count in cell_counts):
        return {"error": "No timestamp-matched ERA5 MSLP and corridor-wind data are available."}
    pi_by_key = {(int(row["date"]), int(row["time"])): float(row["pi"])
                 for row in timeline if row.get("pi") is not None}
    aligned_keys = [key for key in keys if key in pi_by_key]
    if len(aligned_keys) < 3:
        return {"error": "Fewer than three exact timestamp matches between MSLP and PI."}
    key_index = {key: index for index, key in enumerate(keys)}
    domain_arrays = [np.asarray([array[key_index[key]] for key in aligned_keys], dtype=float)
                     for array in pressure]
    raw_domain_arrays = [array.copy() for array in domain_arrays]
    cleaned = []; outlier_counts = []
    for array in domain_arrays:
        filtered, rejected = filter_weather_outliers(array, "msl")
        cleaned.append(np.asarray(filtered, dtype=float)); outlier_counts.append(int(rejected.sum()))
    pi = np.asarray([pi_by_key[key] for key in aligned_keys], dtype=float)
    domain_a, domain_b = cleaned
    delta = domain_a - domain_b
    centre_a = ((clean_domains[0]["lat0"] + clean_domains[0]["lat1"]) / 2.0,
                (clean_domains[0]["lon0"] + clean_domains[0]["lon1"]) / 2.0)
    centre_b = ((clean_domains[1]["lat0"] + clean_domains[1]["lat1"]) / 2.0,
                (clean_domains[1]["lon0"] + clean_domains[1]["lon1"]) / 2.0)
    distance_km = float(RD.haversine_km(*centre_a, *centre_b))
    gradient = delta / max(distance_km / 1000.0, 1e-9)
    correlations = [
        _pressure_pi_relationship_stats(domain_a, pi, clean_domains[0]["name"] + " MSLP",
                                        "domain_a", "hPa"),
        _pressure_pi_relationship_stats(domain_b, pi, clean_domains[1]["name"] + " MSLP",
                                        "domain_b", "hPa"),
        _pressure_pi_relationship_stats(delta, pi, "Delta P (Domain A - Domain B)",
                                        "delta_pressure", "hPa"),
        _pressure_pi_relationship_stats(gradient, pi, "Pressure gradient",
                                        "pressure_gradient", "hPa/1000 km")]
    seasonal = []
    for season in _SEASON_ORDER:
        mask = np.asarray([_season_for_date(key[0]) == season
                           for key in aligned_keys], dtype=bool)
        if int(mask.sum()) >= 3:
            row = _pressure_pi_relationship_stats(delta[mask], pi[mask], season,
                                                  "delta_pressure", "hPa")
            row["season"] = season; seasonal.append(row)

    valid = np.isfinite(delta) & np.isfinite(pi)
    fig, axes = plt.subplots(3, 1, figsize=(11.4, 9.6), dpi=140,
                             gridspec_kw={"height_ratios": [1.0, 1.0, 1.35]})
    plot_times = [datetime.datetime.strptime(f"{d:08d}{t:04d}", "%Y%m%d%H%M")
                  for d, t in aligned_keys]
    axes[0].plot(plot_times, delta, color="#1f5a78", lw=1.15, label=r"$\Delta P$")
    axes[0].axhline(float(np.nanmean(delta)), color="#5f6b73", lw=.9, ls="--",
                    label=r"Mean $\Delta P$")
    axes[0].set_ylabel(r"$\Delta P$ (hPa)"); axes[0].legend(frameon=False, ncol=2, fontsize=8)
    axes[1].plot(plot_times, pi, color="#8f3f3f", lw=1.15, label="Strict PI")
    axes[1].axhline(SCS_DOMINANT_PI_MIN, color="#333333", lw=.9, ls="--",
                    label=f"Threshold ({SCS_DOMINANT_PI_MIN:.2f})")
    display_y = _figure_text(y_label, "Strict Persistence Index")
    display_x = _figure_text(x_label, "Pressure contrast, ΔP (hPa)")
    display_title = _figure_text(
        fig_title, "Two-domain MSLP relationship with Persistence Index")
    axes[1].set_ylabel(display_y); axes[1].set_ylim(0, 1.04)
    axes[1].legend(frameon=False, ncol=2, fontsize=8)
    import matplotlib.dates as mdates
    axes[0].tick_params(labelbottom=False)
    date_locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    axes[1].xaxis.set_major_locator(date_locator)
    axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(date_locator))
    axes[1].set_xlabel("Time (UTC)")
    if np.any(valid):
        axes[2].scatter(delta[valid], pi[valid], s=18, alpha=.32, color="#1f5a78",
                        edgecolors="none", rasterized=True)
        primary = correlations[2]
        if primary.get("slope") is not None:
            xx = np.linspace(float(np.nanmin(delta[valid])), float(np.nanmax(delta[valid])), 100)
            yy = primary["slope"] * xx + primary["intercept"]
            axes[2].plot(xx, yy, color="#8f3f3f", lw=1.8, label="OLS fit")
            xv = delta[valid]; yv = pi[valid]; nfit = len(xv)
            if nfit > 2 and float(np.sum((xv - np.mean(xv)) ** 2)) > 0:
                fitted = primary["slope"] * xv + primary["intercept"]
                se = math.sqrt(float(np.sum((yv - fitted) ** 2)) / max(nfit - 2, 1))
                sxx = float(np.sum((xv - np.mean(xv)) ** 2))
                band = 1.96 * se * np.sqrt(1.0 / nfit + (xx - np.mean(xv)) ** 2 / sxx)
                axes[2].fill_between(xx, yy - band, yy + band, color="#8f3f3f", alpha=.14,
                                     linewidth=0, label="95% CI")
        p_text = primary.get("autocorrelation_adjusted_p_text") or "NA"
        axes[2].text(.02, .96, f"r = {primary.get('r', float('nan')):.3f}\n"
                     f"p(adjusted) = {p_text}\nn = {int(primary.get('n') or 0)}",
                     transform=axes[2].transAxes, va="top", ha="left", fontsize=8,
                     bbox={"facecolor":"white", "edgecolor":"#bfc8cd", "alpha":.9,
                           "boxstyle":"round,pad=0.35"})
    axes[2].set_xlabel(display_x)
    axes[2].set_ylabel(display_y); axes[2].set_ylim(0, 1.04)
    axes[2].legend(frameon=False, fontsize=8, loc="best")
    for index, axis in enumerate(axes):
        axis.grid(axis="y", color="#d9dee2", lw=.55)
        axis.spines["top"].set_visible(False); axis.spines["right"].set_visible(False)
        axis.text(-.065, 1.02, f"({chr(97 + index)})", transform=axis.transAxes,
                  fontweight="bold", fontsize=10)
    axes[0].set_title("Area-mean pressure contrast and SCS wind persistence",
                      loc="left", fontweight="bold", fontsize=11)
    fig.suptitle(display_title,
                 fontsize=13, fontweight="bold", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .975)); png = _png(fig)
    finite_delta = delta[np.isfinite(delta)]
    finite_gradient = gradient[np.isfinite(gradient)]
    corridor_name = _figure_text(corridor_name, "Selected corridor", 80)
    box_label = (f"{corridor_name}: {corridor[0]:g}-{corridor[1]:g} deg N, "
                 f"{corridor[2]:g}-{corridor[3]:g} deg E")
    full_rows = []
    for index, ((date_value, time_value), timestamp) in enumerate(zip(aligned_keys, plot_times)):
        full_rows.append({"timestamp_utc": timestamp.strftime("%Y-%m-%d %H:%M"),
                          "season": _season_for_date(date_value),
                          "domain_a_mslp_raw_hpa": float(raw_domain_arrays[0][index]),
                          "domain_b_mslp_raw_hpa": float(raw_domain_arrays[1][index]),
                          "domain_a_mslp_filtered_hpa": (float(domain_a[index]) if np.isfinite(domain_a[index]) else None),
                          "domain_b_mslp_filtered_hpa": (float(domain_b[index]) if np.isfinite(domain_b[index]) else None),
                          "delta_pressure_hpa": (float(delta[index]) if np.isfinite(delta[index]) else None),
                          "pressure_gradient_hpa_per_1000km": (float(gradient[index]) if np.isfinite(gradient[index]) else None),
                          "strict_persistence_index": float(pi[index])})
    result = {"ok": True, "domains": clean_domains, "corridor": list(corridor),
            "box_label": box_label, "corridor_name": corridor_name,
            "n_aligned": len(aligned_keys),
            "domain_cell_counts": cell_counts, "outliers_removed": outlier_counts,
            "distance_km": distance_km,
            "mean_delta_pressure_hpa": (float(np.mean(finite_delta)) if finite_delta.size else None),
            "std_delta_pressure_hpa": (float(np.std(finite_delta)) if finite_delta.size else None),
            "mean_gradient_hpa_per_1000km": (float(np.mean(finite_gradient)) if finite_gradient.size else None),
            "std_gradient_hpa_per_1000km": (float(np.std(finite_gradient)) if finite_gradient.size else None),
            "correlations": correlations, "seasonal": seasonal,
            "fig": "data:image/png;base64," + base64.b64encode(png).decode()}
    _PPI_CACHE["last"] = {"result": result, "full_rows": full_rows, "png": png,
                          "tag": f"{month}{year}_{start_date}_{days}d"}
    return result


# Default rainfall-comparison boxes (lat_min, lat_max, lon_min, lon_max)
MALAYSIA_BOX = (0.5, 7.5, 99.5, 119.5)
SCS_BOX = (2.0, 21.0, 105.0, 120.0)


def box_field_series(month, year, start_date, days, box, sn, scale=1.0):
    """Per-timestamp box-AVERAGED value of a 2-D field `sn` (e.g. 'tp') across the
    Section-1 period. Returns ((YYYYMMDD, HHMM) timestamps, values)."""
    la0, la1, lo0, lo1 = box
    mylist, si, ei = months_in_range(start_date, days)
    vals = {}
    for (mon, yr) in mylist:
        path = find_2d(mon, yr)
        if not path:
            continue
        lats = lons = None; latm = lonm = None
        with open(path, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
                if start_date and d > ei:
                    ec.codes_release(gid); break
                if start_date and d < si:
                    ec.codes_release(gid); continue
                s = ec.codes_get(gid, "shortName")
                if s == sn:
                    if lats is None:
                        lats, lons, Ni, Nj = grid_axes(gid)
                        latm = (lats >= la0) & (lats <= la1)
                        lonm = (lons >= lo0) & (lons <= lo1)
                    else:
                        Ni = len(lons); Nj = len(lats)
                    arr = ec.codes_get_values(gid).reshape(Nj, Ni)
                    if latm is not None and latm.any() and lonm.any():
                        sub = arr[np.ix_(latm, lonm)]
                        avg = (float(np.nanmean(sub)) * scale) if sub.size else float("nan")
                    else:
                        avg = float("nan")
                    vals[(d, t)] = avg
                ec.codes_release(gid)
    keys = sorted(vals)
    return keys, [vals[k] for k in keys]


def rain_ratio_boxes(month, year, start_date, days, box_a=MALAYSIA_BOX, box_b=SCS_BOX,
                     name_a="Malaysia", name_b="SCS", fig_title=None,
                     x_label=None, y_label=None):
    """Seasonal precipitation RATIO between two AREAS (boxes) instead of single points:
    box-averaged ERA5 total precipitation is summed per meteorological season for each
    box, then ratio = total(A)/total(B). Period from Section 1."""
    tsa, va = box_field_series(month, year, start_date, days, box_a, "tp", scale=1000.0)   # mm/step
    tsb, vb = box_field_series(month, year, start_date, days, box_b, "tp", scale=1000.0)
    if not tsa or not tsb:
        return {"error": f"No precipitation (tp) data for {month} {year} at this period."}
    raw_va = np.asarray(va, dtype=float); raw_vb = np.asarray(vb, dtype=float)
    va, out_a = filter_weather_outliers(raw_va, "tp")
    vb, out_b = filter_weather_outliers(raw_vb, "tp")

    def seasonal_totals(timestamps, vals):
        tot = {s: 0.0 for s in _SEASON_ORDER}; cnt = {s: 0 for s in _SEASON_ORDER}
        for stamp, v in zip(timestamps, vals):
            if not np.isfinite(v):
                continue
            d = stamp[0]
            s = _season_for_date(d)
            tot[s] += max(v, 0.0); cnt[s] += 1
        return tot, cnt
    ta_s, ca_s = seasonal_totals(tsa, va)
    tb_s, cb_s = seasonal_totals(tsb, vb)
    rows = []
    for s in _SEASON_ORDER:
        n = max(ca_s[s], cb_s[s])
        if n == 0:
            continue
        A = ta_s[s]; B = tb_s[s]
        ratio = (A / B) if B > 1e-9 else None
        rows.append({"season": s, "n": int(n),
                     "total_a": round(A, 1), "total_b": round(B, 1),
                     "mean_a": round(A / ca_s[s], 3) if ca_s[s] else 0.0,
                     "mean_b": round(B / cb_s[s], 3) if cb_s[s] else 0.0,
                     "ratio": (round(ratio, 3) if ratio is not None else None)})
    if not rows:
        return {"error": "No valid precipitation samples in the boxes for this period."}

    # Align both boxes by exact ERA5 timestamp, then sum the sub-daily values to
    # daily totals. A daily ratio is more stable than an instantaneous ratio when
    # the SCS denominator is close to zero.
    map_a = dict(zip(tsa, va)); map_b = dict(zip(tsb, vb))
    daily = {}
    for stamp in sorted(set(map_a).intersection(map_b)):
        d = int(stamp[0]); a = map_a[stamp]; b = map_b[stamp]
        rec = daily.setdefault(d, [0.0, 0.0, 0, 0])
        if np.isfinite(a):
            rec[0] += max(float(a), 0.0); rec[2] += 1
        if np.isfinite(b):
            rec[1] += max(float(b), 0.0); rec[3] += 1
    # Ratios on almost-dry denominator days are numerically unstable and do not
    # represent a meaningful regional comparison.
    positive_b = [rec[1] for rec in daily.values() if rec[1] > 1e-9 and rec[3]]
    denominator_floor = max(0.1, 0.05 * float(np.median(positive_b))) if positive_b else 0.1
    daily_rows = []; denominator_rejected = 0
    for d in sorted(daily):
        A, B, na, nb = daily[d]
        if not na or not nb:
            continue
        ratio = (A / B) if B >= denominator_floor else None
        if ratio is None:
            denominator_rejected += 1
        daily_rows.append({
            "date": f"{d // 10000:04d}-{(d // 100) % 100:02d}-{d % 100:02d}",
            "total_a": round(A, 3), "total_b": round(B, 3),
            "ratio": round(ratio, 4) if ratio is not None else None,
        })

    raw_ratios = [r["ratio"] if r["ratio"] is not None else np.nan for r in daily_rows]
    clean_ratios, ratio_out = filter_weather_outliers(raw_ratios, "ratio")
    for row, value, rejected in zip(daily_rows, clean_ratios, ratio_out):
        if rejected:
            row["ratio"] = None
            row["outlier_removed"] = True
        elif np.isfinite(value):
            row["ratio"] = round(float(value), 4)

    full_rows = []
    raw_map_a = dict(zip(tsa, raw_va)); raw_map_b = dict(zip(tsb, raw_vb))
    filtered_map_a = dict(zip(tsa, va)); filtered_map_b = dict(zip(tsb, vb))
    for date_value, time_value in sorted(set(tsa).intersection(tsb)):
        key = (date_value, time_value)
        full_rows.append({
            "timestamp_utc": datetime.datetime.strptime(
                f"{int(date_value):08d}{int(time_value):04d}", "%Y%m%d%H%M").strftime("%Y-%m-%d %H:%M"),
            "season": _season_for_date(date_value),
            "box_a_raw_mm": float(raw_map_a[key]), "box_b_raw_mm": float(raw_map_b[key]),
            "box_a_filtered_mm": (float(filtered_map_a[key]) if np.isfinite(filtered_map_a[key]) else None),
            "box_b_filtered_mm": (float(filtered_map_b[key]) if np.isfinite(filtered_map_b[key]) else None)})
    title = _figure_text(fig_title, "Area precipitation comparison")
    xlabel = _figure_text(x_label, "")
    ylabel = _figure_text(y_label, "")
    png = RD.plot_rain_ratio(rows, name_a=name_a, name_b=name_b, title=title,
                             xlabel=xlabel, ylabel=ylabel)
    ts_png = RD.plot_rain_ratio_timeseries(
        daily_rows, name_a=name_a, name_b=name_b,
        title=title + " through time", xlabel=xlabel, ylabel=ylabel)
    result = {"ok": True, "rows": rows, "name_a": name_a, "name_b": name_b,
            "box_a": list(box_a), "box_b": list(box_b),
            "daily": daily_rows, "n_days": len(daily_rows),
            "outliers_removed": int(out_a.sum() + out_b.sum() + ratio_out.sum()),
            "ratio_outliers_removed": int(ratio_out.sum()),
            "near_zero_denominator_days": int(denominator_rejected),
            "ratio_denominator_floor_mm": round(denominator_floor, 4),
            "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
            "ts_fig": "data:image/png;base64," + base64.b64encode(ts_png).decode()}
    _RAIN_RATIO_CACHE["last"] = {"result": result, "full_rows": full_rows,
                                 "png": png, "time_png": ts_png,
                                 "tag": f"{month}{year}_{start_date}_{days}d"}
    return result


# ==================== ML trajectory first screening ====================
ML_PATH_WEATHER_FIELDS = (
    "u10", "v10", "t2m_c", "surface_pressure_hpa", "mslp_hpa",
    "blh_m", "friction_velocity", "precip_mm")


def available_ml_path_models():
    """Discover trusted local station/path models using small JSON sidecars only."""
    models = []
    if not os.path.isdir(ML_TRAJ_OUT):
        return models
    for root, _dirs, files in os.walk(ML_TRAJ_OUT):
        for filename, kind, metadata_name, report_name in (
                ("best_trajectory_model.joblib", "station", "dataset_metadata.json", "training_report.json"),
                ("best_path_weather_model.joblib", "path_weather", "path_weather_metadata.json", "path_weather_training_report.json")):
            if filename not in files:
                continue
            try:
                with open(os.path.join(root, metadata_name), encoding="utf-8") as handle:
                    metadata = json.load(handle)
                with open(os.path.join(root, report_name), encoding="utf-8") as handle:
                    report = json.load(handle)
                source = metadata["source"]
                if kind == "station" and metadata.get("feature_mode") != "operational":
                    continue
                if not all(math.isfinite(float(source[key])) for key in ("lat", "lon")):
                    continue
            except (OSError, ValueError, TypeError, KeyError):
                continue
            relative = os.path.relpath(os.path.join(root, filename), ML_TRAJ_OUT).replace("\\", "/")
            folder = os.path.basename(root)
            algorithm = str(report.get("best_algorithm") or "Trajectory model")
            test = report.get("chronological_test") or {}
            models.append({
                "id": relative, "npp": str(source.get("name") or folder), "kind": kind,
                "label": f"{'Station-only' if kind == 'station' else 'Path-weather'} · {algorithm} — {folder}",
                "algorithm": algorithm, "folder": folder,
                "source": {"lat": float(source["lat"]), "lon": float(source["lon"]),
                           "elev": float(source.get("elev", 10.0))},
                "run_hours": int(metadata.get("run_hours", 72)),
                "lead_step_h": int(metadata.get("lead_step_h", 3)),
                "lags": list(metadata.get("lags", [0, 3, 6, 12])),
                "n_sequences": int(metadata.get("n_samples", metadata.get("n_sequences", 0))),
                "test_sequences": int((report.get("split") or {}).get("test", report.get("n_test_sequences", 0))),
                "holdout_mean_error_km": test.get("mean_path_error_km"),
                "holdout_endpoint_error_km": test.get("endpoint_mae_km"),
                "promoted": report.get("promoted_over_station_only"),
            })
    return sorted(models, key=lambda item: (item["npp"].lower(), item["kind"] != "station",
                                            -item["n_sequences"], item["label"].lower()))


def _ml_inference_module():
    # Reuse the trainer's exact feature contract. When served as __main__, make
    # its lazy import refer to this app rather than creating a second app/cache.
    import sys
    sys.modules.setdefault("weatherDashboardApp", sys.modules[__name__])
    import MachineLearningTrajHYSPLIT as module
    return module


def ml_era5_available_timestamps(year, month):
    """Return exact valid times present in one local ERA5 2-D GRIB file."""
    year, month = int(year), int(month)
    if not 1 <= month <= 12:
        raise ValueError("ERA5 month must be between 1 and 12.")
    path = find_2d(MONTHS[month - 1], year)
    if not path:
        raise FileNotFoundError(f"No local {MONTHS[month - 1]}{year}2Dgrib.grib file.")
    key = (os.path.realpath(path), os.path.getmtime(path), os.path.getsize(path))
    cached = _ML_ERA5_TIMESTAMP_CACHE.get(key)
    if cached is not None:
        return cached
    with _LOCK:
        stamps = list_timestamps(path)
    values = []
    for date_value, time_value in stamps:
        text = str(int(date_value))
        if len(text) != 8:
            continue
        values.append({
            "value": f"{text[:4]}-{text[4:6]}-{text[6:8]}T{int(time_value) // 100:02d}:{int(time_value) % 100:02d}",
            "label": stamp_label(int(date_value), int(time_value)) + " UTC"})
    while len(_ML_ERA5_TIMESTAMP_CACHE) >= 6:
        _ML_ERA5_TIMESTAMP_CACHE.pop(next(iter(_ML_ERA5_TIMESTAMP_CACHE)), None)
    _ML_ERA5_TIMESTAMP_CACHE[key] = values
    return values


def read_ml_era5_weather(model_id, stamp_text):
    """Read launch weather and the trained station model's exact historical lags."""
    choices = {item["id"]: item for item in available_ml_path_models()}
    if model_id not in choices:
        raise ValueError("Selected trajectory model is unavailable.")
    try:
        when = datetime.datetime.fromisoformat(str(stamp_text).replace("Z", "+00:00"))
        if when.tzinfo is not None:
            when = when.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    except Exception as exc:
        raise ValueError("Select a valid ERA5 UTC timestamp.") from exc
    if when.minute or when.second or when.microsecond:
        raise ValueError("Select a whole-hour ERA5 UTC timestamp.")
    info = choices[model_id]
    source = info["source"]
    lat, lon = float(source["lat"]), float(source["lon"])
    lags = info["lags"] if info["kind"] == "station" else [0]
    times = [when - datetime.timedelta(hours=int(lag)) for lag in lags]
    versions = []
    for month, year in sorted({(MONTHS[t.month - 1], t.year) for t in times}):
        path = find_2d(month, year)
        versions.append((month, year, os.path.getmtime(path), os.path.getsize(path)) if path
                        else (month, year, None, None))
    key = (model_id, when.isoformat(), tuple(lags), lat, lon, tuple(versions))
    cached = bounded_cache_get(_ML_ERA5_WEATHER_CACHE, key)
    if cached is not None:
        return cached
    module = _ml_inference_module()
    extractor = module.ERA5SourceFeatures(lat, lon, lags=lags)
    with _LOCK:
        records = extractor.read_2d(times)
    raw = records.get(when, {})
    wanted_short_names = {"10u", "10v", "2t", "sp", "msl", "tp"}
    if info["kind"] == "path_weather":
        wanted_short_names.update({"blh", "zust"})
    missing = sorted(wanted_short_names.difference(raw))
    if missing:
        raise RuntimeError("ERA5 variables missing at this timestamp: " + ", ".join(missing))
    weather = {
        "u10": raw["10u"], "v10": raw["10v"],
        "t2m_c": raw["2t"] - 273.15,
        "surface_pressure_hpa": raw["sp"] / 100.0,
        "mslp_hpa": raw["msl"] / 100.0,
        "blh_m": raw.get("blh"), "friction_velocity": raw.get("zust"),
        "precip_mm": max(raw["tp"], 0.0) * 1000.0,
    }
    # Use the same historical feature builder as training, without another GRIB pass.
    extractor.read_2d = lambda _times: records
    features = module.select_feature_mode(extractor.extract([when], include_3d=False)[when],
                                          lags, "operational")
    diagnostics = [{"lag_h": int(lag), "target_utc": t.isoformat(sep=" "),
                    "available": t in records, "persistence_fill": False}
                   for lag, t in zip(lags, times)]
    path = find_2d(MONTHS[when.month - 1], when.year)
    result = {"ok": True, "model": info, "timestamp_utc": when.isoformat(sep=" "),
              "weather": weather, "features": features, "lag_diagnostics": diagnostics,
              "source_coordinate": {"lat": lat, "lon": lon},
              "file": os.path.basename(path) if path else "unavailable"}
    bounded_cache_put(_ML_ERA5_WEATHER_CACHE, key, result, 3)
    return result


def _load_ml_path_model(model_id):
    choices = {item["id"]: item for item in available_ml_path_models()}
    if model_id not in choices:
        raise ValueError("Selected trajectory model is unavailable. Refresh the model list.")
    with _ML_PATH_MODEL_LOCK:
        path = os.path.realpath(os.path.join(ML_TRAJ_OUT, model_id.replace("/", os.sep)))
        base = os.path.realpath(ML_TRAJ_OUT)
        if os.path.commonpath([base, path]) != base or not os.path.isfile(path):
            raise ValueError("Invalid trajectory model path.")
        stat = os.stat(path)
        version = (stat.st_mtime_ns, stat.st_size)
        cached_source = (_ML_PATH_MODEL_CACHE.get("artifact") or {}).get("source", {})
        if (_ML_PATH_MODEL_CACHE.get("id") == model_id and
                _ML_PATH_MODEL_CACHE.get("version") == version and
                cached_source.get("name") == choices[model_id]["npp"] and
                all(cached_source.get(key) == choices[model_id]["source"][key] for key in ("lat", "lon", "elev")) and
                _ML_PATH_MODEL_CACHE.get("artifact") is not None):
            return _ML_PATH_MODEL_CACHE["artifact"], choices[model_id]
        import joblib
        artifact = joblib.load(path)
        required = {"model", "imputer", "target_scaler", "selected_indices",
                    "feature_columns", "target_columns", "source", "lead_hours"}
        if choices[model_id]["kind"] == "path_weather":
            required.update({"target_weights", "target_lower", "target_upper"})
        elif artifact.get("feature_mode") != "operational":
            raise ValueError("First screening requires an operational station-only model.")
        missing = sorted(required.difference(artifact))
        if missing:
            raise ValueError("Model artifact is incomplete: " + ", ".join(missing))
        # Keep only one potentially large model resident. Selecting another NPP
        # releases the previous artifact instead of growing the dashboard cache.
        _ML_PATH_MODEL_CACHE.clear()
        if artifact["source"].get("name") != choices[model_id]["npp"]:
            raise ValueError("Model source does not match its metadata.")
        if not all(abs(float(artifact["source"][key]) - choices[model_id]["source"][key]) < 1e-6
                   for key in ("lat", "lon")):
            raise ValueError("Model coordinates do not match its metadata.")
        _ML_PATH_MODEL_CACHE.update({"id": model_id, "version": version, "artifact": artifact})
        return artifact, choices[model_id]


def _ml_path_state_features(launch, lead_h, run_hours, current_dlat,
                            current_dlon, current_height, previous_step,
                            current_weather, launch_weather):
    valid = launch + datetime.timedelta(hours=float(lead_h))
    features = {}
    for name, value, period in (
            ("hour", valid.hour, 24.0),
            ("doy", valid.timetuple().tm_yday - 1, 365.25),
            ("month", valid.month - 1, 12.0)):
        angle = 2.0 * math.pi * float(value) / period
        features[name + "_sin"] = math.sin(angle)
        features[name + "_cos"] = math.cos(angle)
    features.update({
        "lead_fraction": float(lead_h) / max(float(run_hours), 1.0),
        "current_dlat": float(current_dlat), "current_dlon": float(current_dlon),
        "current_height_m": float(current_height),
        "previous_step_dlat": float(previous_step[0]),
        "previous_step_dlon": float(previous_step[1]),
    })
    for prefix, weather in (("current", current_weather), ("launch", launch_weather)):
        for name in ML_PATH_WEATHER_FIELDS:
            features[f"{prefix}_{name}"] = float(weather[name])
        u, v = float(weather["u10"]), float(weather["v10"])
        speed = math.hypot(u, v)
        features[f"{prefix}_wind_speed"] = speed
        features[f"{prefix}_wind_unit_east"] = u / speed if speed > 0 else 0.0
        features[f"{prefix}_wind_unit_north"] = v / speed if speed > 0 else 0.0
    return features


def _ml_path_rollout(artifact, launch, weather):
    source = artifact["source"]
    leads = [int(value) for value in artifact["lead_hours"]]
    run_hours = int(artifact.get("run_hours", leads[-1]))
    current_dlat = current_dlon = 0.0
    height = float(source.get("elev", 10.0) or 10.0)
    previous_step = (0.0, 0.0)
    current_weather = dict(weather); launch_weather = dict(weather)
    points = [[float(source["lat"]), float(source["lon"]), height]]
    target_index = {name: index for index, name in enumerate(artifact["target_columns"])}
    for lead in leads[:-1]:
        features = _ml_path_state_features(
            launch, lead, run_hours, current_dlat, current_dlon, height,
            previous_step, current_weather, launch_weather)
        row = np.asarray([[features.get(name.replace("f__", ""), np.nan)
                           for name in artifact["feature_columns"]]], dtype=float)
        values = artifact["imputer"].transform(row)[:, artifact["selected_indices"]]
        scaled = artifact["model"].predict(values)
        predicted = artifact["target_scaler"].inverse_transform(
            scaled / artifact["target_weights"])[0]
        predicted = np.clip(predicted, artifact["target_lower"], artifact["target_upper"])
        step = (float(predicted[target_index["y__step_dlat"]]),
                float(predicted[target_index["y__step_dlon"]]))
        current_dlat += step[0]; current_dlon += step[1]
        height = max(0.0, float(predicted[target_index["y__next_height_m"]]))
        current_weather = {
            name: float(predicted[target_index["y__next_" + name]])
            for name in ML_PATH_WEATHER_FIELDS}
        previous_step = step
        points.append([float(source["lat"]) + current_dlat,
                       float(source["lon"]) + current_dlon, height])
    return leads, points


def _plot_ml_path_prediction(source, launch, leads, points, model_label):
    lats = np.asarray([point[0] for point in points], dtype=float)
    lons = np.asarray([point[1] for point in points], dtype=float)
    fig, ax = plt.subplots(figsize=(9.2, 7.0), dpi=120)
    try:
        TRAJ._draw_landsea(ax, BASE_DIR)
    except Exception:
        pass
    ax.plot(lons, lats, color="#c83e3e", linewidth=2.6, zorder=5,
            label="ML predicted trajectory")
    ax.scatter(lons, lats, s=13, color="#c83e3e", edgecolor="white",
               linewidth=.35, zorder=6)
    ax.plot(lons[0], lats[0], marker="*", markersize=17, color="#f0b33c",
            markeredgecolor="#15394a", zorder=8, label=str(source.get("name", "NPP")))
    ax.plot(lons[-1], lats[-1], marker="X", markersize=9, color="#55286f",
            markeredgecolor="white", zorder=8, label=f"Endpoint {leads[-1]} h")
    for index in range(0, len(points), max(1, int(round(12 / max(leads[1] - leads[0], 1))))):
        ax.annotate(f"{leads[index]} h", (lons[index], lats[index]),
                    xytext=(4, 4), textcoords="offset points", fontsize=7,
                    color="#274657", zorder=9)
    lon_pad = max(2.0, (float(np.nanmax(lons)) - float(np.nanmin(lons))) * .12)
    lat_pad = max(2.0, (float(np.nanmax(lats)) - float(np.nanmin(lats))) * .12)
    ax.set_xlim(float(np.nanmin(lons)) - lon_pad, float(np.nanmax(lons)) + lon_pad)
    ax.set_ylim(float(np.nanmin(lats)) - lat_pad, float(np.nanmax(lats)) + lat_pad)
    ax.set_title(f"First-screening ML trajectory from {source.get('name', 'NPP')}\n"
                 f"{launch:%Y-%m-%d %H:%M} UTC · {model_label}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(True, alpha=.25); ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()


def predict_ml_path_dashboard(model_id, launch_text, weather, weather_mode="manual"):
    artifact, info = _load_ml_path_model(model_id)
    info = dict(info)
    info["source"] = {key: float(artifact["source"].get(key, 10.0)) for key in ("lat", "lon", "elev")}
    info["run_hours"] = int(artifact["lead_hours"][-1])
    info["lead_step_h"] = int(artifact["lead_hours"][1] - artifact["lead_hours"][0])
    try:
        launch = datetime.datetime.fromisoformat(str(launch_text).replace("Z", "+00:00"))
        if launch.tzinfo is not None:
            launch = launch.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    except Exception as exc:
        raise ValueError("Prediction date/time must be a valid UTC date.") from exc
    if launch.minute or launch.second or launch.microsecond:
        raise ValueError("Use a whole-hour UTC launch so ML and HYSPLIT share the same start.")
    if weather_mode not in ("manual", "era5"):
        raise ValueError("Weather source must be manual or era5.")
    era5_input = read_ml_era5_weather(model_id, launch.isoformat()) if weather_mode == "era5" else None
    if era5_input:
        weather = era5_input["weather"]
    clean = {}
    bounds = {
        "u10": (-100, 100), "v10": (-100, 100), "t2m_c": (-100, 70),
        "surface_pressure_hpa": (300, 1100), "mslp_hpa": (800, 1100),
        "blh_m": (0, 10000), "friction_velocity": (0, 10),
        "precip_mm": (0, 1000)}
    required_weather = (ML_PATH_WEATHER_FIELDS if info["kind"] == "path_weather" else
                        ("u10", "v10", "t2m_c", "surface_pressure_hpa", "mslp_hpa", "precip_mm"))
    for name in required_weather:
        try:
            value = float(weather[name])
        except Exception as exc:
            raise ValueError(f"{name} must be numeric.") from exc
        lower, upper = bounds[name]
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{name} must be between {lower:g} and {upper:g}.")
        clean[name] = value
    diagnostics = []
    warnings = []
    if info["kind"] == "station":
        module = _ml_inference_module()
        if era5_input:
            features = era5_input["features"]
            diagnostics = era5_input["lag_diagnostics"]
            if any(not row["available"] for row in diagnostics):
                warnings.append("Some historical ERA5 lags are unavailable; training median imputation is used.")
        else:
            observations = [module._normalise_live_record(clean, launch)]
            features, diagnostics = module.build_live_features(launch, artifact["lags"], observations)
            warnings.append("Manual launch weather is repeated for missing historical lags (persistence); this is less informative than observed history.")
        target = module.model_predict(artifact, features)
        frame = module.target_frame(target, artifact, launch)
        leads = list(artifact["lead_hours"])
        points = frame[["latitude", "longitude", "height_m"]].to_numpy(float).tolist()
    else:
        leads, points = _ml_path_rollout(artifact, launch, clean)
    source = artifact["source"]
    rows = []
    path_km = 0.0; max_distance = 0.0
    for index, (lead, point) in enumerate(zip(leads, points)):
        if index:
            path_km += RD.haversine_km(points[index - 1][0], points[index - 1][1],
                                        point[0], point[1])
        distance = RD.haversine_km(float(source["lat"]), float(source["lon"]),
                                   point[0], point[1])
        max_distance = max(max_distance, distance)
        rows.append({"lead_h": int(lead),
                     "valid_utc": (launch + datetime.timedelta(hours=int(lead))).isoformat(sep=" "),
                     "lat": point[0], "lon": point[1], "height_m": point[2],
                     "source_distance_km": distance})
    png = _plot_ml_path_prediction(source, launch, leads, points, info["label"])
    import uuid
    prediction = {"ok": True, "prediction_id": uuid.uuid4().hex,
            "model": info, "launch_utc": launch.isoformat(sep=" "),
            "weather_mode": weather_mode, "lag_diagnostics": diagnostics, "input_warnings": warnings,
            "weather": clean, "points": rows,
            "endpoint": rows[-1], "path_length_km": path_km,
            "max_source_distance_km": max_distance,
            "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
            "warning": ("First-screening statistical surrogate only, not validated for emergency decisions. "
                        "HYSPLIT comparison is model-to-model validation, not observed ground truth.")}
    with _CACHE_LOCK:
        _ML_PREDICTION_CACHE.clear()
        _ML_PREDICTION_CACHE.update({"id": prediction["prediction_id"], "prediction": prediction})
    return prediction


def _run_ml_reference_hysplit(source, launch, run_hours, met_source="ERA5"):
    """Run a fresh reference in an isolated, auto-cleaned sibling of working."""
    import tempfile
    import shutil
    if met_source not in MET_SOURCES:
        raise ValueError("Select ERA5, GDAS or NCEP reference meteorology.")
    end = launch + datetime.timedelta(hours=int(run_hours))
    met_files = met_files_for(met_source, launch, end)
    missing = [os.path.join(folder, filename) for folder, filename in met_files
               if not os.path.isfile(os.path.join(folder, filename))]
    if missing:
        return {"ok": False, "error": f"Missing {met_source} ARL meteorology: " + ", ".join(missing),
                "required_met": [filename for _folder, filename in met_files]}
    template_path = traj_template_path()
    if not os.path.isfile(template_path):
        return {"ok": False, "error": "Trajectory CONTROL template is unavailable."}
    try:
        template = TRAJ.read_control_template(template_path)
        # Sibling of working keeps ../bdyfiles paths valid, but never touches
        # shared CONTROL/SETUP, archived TDUMP, or another simulation's dumps.
        with tempfile.TemporaryDirectory(prefix="ml_reference_",
                                         dir=os.path.dirname(HYSPLIT_WORKING)) as working:
            control, _ = TRAJ.build_control(
                launch.year, launch.month, launch.day, launch.hour,
                [(float(source["lat"]), float(source["lon"]),
                  float(source.get("elev", 10.0)))],
                int(run_hours), template, outfile="tdump", met_files=met_files)
            with open(os.path.join(working, "CONTROL"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write(control)
            ascdata = os.path.join(HYSPLIT_WORKING, "ASCDATA.CFG")
            if os.path.isfile(ascdata):
                shutil.copy2(ascdata, os.path.join(working, "ASCDATA.CFG"))
            ok, log = TRAJ.run_hysplit(working, HYSPLIT_EXE, timeout=600, output_file="tdump")
            outpath = os.path.join(working, "tdump")
            if not ok or not os.path.isfile(outpath):
                return {"ok": False,
                        "error": "HYSPLIT reference trajectory failed: " +
                                 str(log or "tdump was not produced")[-1200:],
                        "required_met": [filename for _folder, filename in met_files]}
            rows = TRAJ.clean_tdump(TRAJ.parse_tdump(outpath))
            rows = sorted([row for row in rows if int(row.get("trajectory", 1)) == 1
                           and float(row.get("age_h", -1)) >= 0],
                          key=lambda row: float(row["age_h"]))
            if len(rows) < 2:
                return {"ok": False, "error": "HYSPLIT returned fewer than two forward trajectory points."}
            first = rows[0]
            if (abs(float(first["age_h"])) > .01 or
                    TRAJ.haversine_km(float(source["lat"]), float(source["lon"]),
                                      first["latitude"], first["longitude"]) > 1.0):
                return {"ok": False, "error": "HYSPLIT source/launch does not match the ML prediction."}
            return {"ok": True, "rows": rows, "met_source": met_source,
                    "met_files": [filename for _folder, filename in met_files]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _plot_ml_hysplit_comparison(source, launch, comparison, model_label):
    rows = comparison["rows"]
    leads = np.asarray([row["lead_h"] for row in rows], dtype=float)
    pred_lats = np.asarray([row["predicted_lat"] for row in rows], dtype=float)
    pred_lons = np.asarray([row["predicted_lon"] for row in rows], dtype=float)
    actual_lats = np.asarray([row["hysplit_lat"] for row in rows], dtype=float)
    actual_lons = np.asarray([row["hysplit_lon"] for row in rows], dtype=float)
    errors = np.asarray([row["horizontal_error_km"] for row in rows], dtype=float)
    fig, (ax, err_ax) = plt.subplots(
        2, 1, figsize=(9.4, 9.2), dpi=120,
        gridspec_kw={"height_ratios": [3.1, 1.15]})
    try:
        TRAJ._draw_landsea(ax, BASE_DIR)
    except Exception:
        pass
    ax.plot(actual_lons, actual_lats, color="#15667f", linewidth=2.8,
            marker="o", markersize=3.2,
            label=f"HYSPLIT {comparison.get('met_source', 'ERA5')} reference", zorder=6)
    ax.plot(pred_lons, pred_lats, "--", color="#c83e3e", linewidth=2.6,
            marker="o", markersize=3.0, label="ML prediction", zorder=7)
    ax.plot(float(source["lon"]), float(source["lat"]), marker="*", markersize=17,
            color="#f0b33c", markeredgecolor="#15394a", label=str(source.get("name", "NPP")),
            zorder=9)
    all_lons = np.r_[actual_lons, pred_lons]; all_lats = np.r_[actual_lats, pred_lats]
    lon_pad = max(2.0, float(np.ptp(all_lons)) * .12)
    lat_pad = max(2.0, float(np.ptp(all_lats)) * .12)
    ax.set_xlim(float(np.min(all_lons)) - lon_pad, float(np.max(all_lons)) + lon_pad)
    ax.set_ylim(float(np.min(all_lats)) - lat_pad, float(np.max(all_lats)) + lat_pad)
    ax.set_title(f"ML prediction vs HYSPLIT {comparison.get('met_source', 'ERA5')} from {source.get('name', 'NPP')}\n"
                 f"{launch:%Y-%m-%d %H:%M} UTC · {model_label}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.grid(True, alpha=.25); ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="datalim")
    err_ax.plot(leads, errors, color="#6d3d86", linewidth=2.2, marker="o", markersize=4)
    err_ax.fill_between(leads, 0, errors, color="#6d3d86", alpha=.12)
    err_ax.axhline(comparison["metrics"]["mean_error_km"], color="#d07b32",
                   linestyle="--", linewidth=1.4,
                   label=f"Mean = {comparison['metrics']['mean_error_km']:.1f} km")
    err_ax.set_title("Horizontal separation error by forecast lead")
    err_ax.set_xlabel("Forecast lead (h)"); err_ax.set_ylabel("Error (km)")
    err_ax.set_xlim(float(np.min(leads)), float(np.max(leads)))
    err_ax.set_ylim(bottom=0); err_ax.grid(True, alpha=.25); err_ax.legend(loc="best")
    fig.tight_layout(); buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight"); plt.close(fig)
    return buffer.getvalue()


def add_ml_hysplit_comparison(prediction, met_source="ERA5", progress_id=None):
    prediction = dict(prediction)  # Never replace the cached standalone ML figure.
    model_info = prediction["model"]
    source = dict(model_info["source"]); source["name"] = model_info["npp"]
    launch = datetime.datetime.fromisoformat(prediction["launch_utc"])
    run_hours = int(model_info.get("run_hours", 72))
    _update_job_progress(_ML_TRAJECTORY_PROGRESS, progress_id, "hysplit",
                         f"Running fresh HYSPLIT {met_source}: {source['name']}, {launch:%Y-%m-%d %H:%M} UTC, {run_hours} h")
    reference = _run_ml_reference_hysplit(source, launch, run_hours, met_source)
    if not reference.get("ok"):
        prediction["comparison"] = reference
        _update_job_progress(_ML_TRAJECTORY_PROGRESS, progress_id, "error",
                             reference.get("error", "HYSPLIT failed"), status="error", done=True)
        return prediction
    _update_job_progress(_ML_TRAJECTORY_PROGRESS, progress_id, "alignment",
                         "Aligning actual and predicted positions at identical forecast leads...")
    reference_rows = reference["rows"]
    ages = np.asarray([float(row["age_h"]) for row in reference_rows])
    ages, unique = np.unique(ages, return_index=True)
    latitudes = np.asarray([float(row["latitude"]) for row in reference_rows])[unique]
    longitudes = np.unwrap(np.radians(
        np.asarray([float(row["longitude"]) for row in reference_rows])[unique]))
    heights = np.asarray([float(row["elevation_m"]) for row in reference_rows])[unique]
    comparison_rows = []
    for predicted in sorted(prediction["points"], key=lambda row: row["lead_h"]):
        lead = float(predicted["lead_h"])
        if lead < ages[0] or lead > ages[-1]:
            continue  # No nearest-hour substitution and no extrapolated reference.
        actual_lat = float(np.interp(lead, ages, latitudes))
        actual_lon = float((np.degrees(np.interp(lead, ages, longitudes)) + 180) % 360 - 180)
        actual_height = float(np.interp(lead, ages, heights))
        comparison_rows.append({
            "lead_h": int(lead), "valid_utc": predicted["valid_utc"],
            "predicted_lat": predicted["lat"], "predicted_lon": predicted["lon"],
            "predicted_height_m": predicted["height_m"],
            "hysplit_lat": actual_lat, "hysplit_lon": actual_lon,
            "hysplit_height_m": actual_height,
            "horizontal_error_km": TRAJ.haversine_km(
                predicted["lat"], predicted["lon"], actual_lat, actual_lon),
            "height_error_m": abs(float(predicted["height_m"]) - actual_height),
        })
    if len(comparison_rows) < 2:
        prediction["comparison"] = {"ok": False,
            "error": "HYSPLIT and ML trajectories had fewer than two matching lead times."}
        _update_job_progress(_ML_TRAJECTORY_PROGRESS, progress_id, "error",
                             prediction["comparison"]["error"], status="error", done=True)
        return prediction
    errors = np.asarray([row["horizontal_error_km"] for row in comparison_rows])
    height_errors = np.asarray([row["height_error_m"] for row in comparison_rows])
    complete = comparison_rows[-1]["lead_h"] == run_hours
    metrics = {
        "n_matching_points": len(comparison_rows),
        "mean_error_km": float(np.mean(errors)),
        "std_error_km": float(np.std(errors, ddof=1)),
        "median_error_km": float(np.median(errors)),
        "rmse_km": float(np.sqrt(np.mean(errors ** 2))),
        "p90_error_km": float(np.percentile(errors, 90)),
        "maximum_error_km": float(np.max(errors)),
        "endpoint_error_km": float(errors[-1]) if complete else None,
        "mean_height_error_m": float(np.mean(height_errors)),
        "std_height_error_m": float(np.std(height_errors, ddof=1)),
        "last_matching_lead_h": comparison_rows[-1]["lead_h"],
    }
    comparison = {
        "ok": True, "reference": f"HYSPLIT driven by local {met_source} ARL",
        "met_source": met_source, "rows": comparison_rows, "metrics": metrics,
        "complete": complete, "actual_duration_h": float(ages[-1]),
        "met_files": reference.get("met_files", []),
        "alignment": "Linear interpolation at ML leads; longitude unwrapped; no extrapolation",
        "warning": "" if complete else
            f"Partial reference: HYSPLIT reached {ages[-1]:g} h, not {run_hours} h. Endpoint error is unavailable.",
    }
    _update_job_progress(_ML_TRAJECTORY_PROGRESS, progress_id, "plot",
                         "Plotting both pathways on a map and separation error over time...")
    png = _plot_ml_hysplit_comparison(source, launch, comparison, model_info["label"])
    comparison["fig"] = "data:image/png;base64," + base64.b64encode(png).decode()
    prediction["comparison"] = comparison
    _update_job_progress(_ML_TRAJECTORY_PROGRESS, progress_id, "complete",
                         f"Comparison ready: {len(comparison_rows)} matching points.",
                         status="success", done=True)
    return prediction


def compare_ml_dashboard_prediction(prediction_id, met_source="ERA5"):
    if met_source not in MET_SOURCES:
        raise ValueError("Select valid reference meteorology.")
    with _CACHE_LOCK:
        if not prediction_id or _ML_PREDICTION_CACHE.get("id") != prediction_id:
            raise ValueError("Prediction is no longer active. Predict again before running the comparison.")
        prediction = _ML_PREDICTION_CACHE["prediction"]
        _ML_TRAJECTORY_PROGRESS.pop(prediction_id, None)
    if not _CLUSTER_RUN_LOCK.acquire(blocking=False):
        message = "Another trajectory/clustering job is active. Wait for it to finish."
        _update_job_progress(_ML_TRAJECTORY_PROGRESS, prediction_id, "busy",
                             message, status="error", done=True)
        return {**prediction, "comparison": {"ok": False, "error": message}}
    try:
        return add_ml_hysplit_comparison(prediction, met_source, prediction_id)
    except Exception as exc:
        _update_job_progress(_ML_TRAJECTORY_PROGRESS, prediction_id, "error",
                             str(exc), status="error", done=True)
        raise
    finally:
        _CLUSTER_RUN_LOCK.release()


# ==================== OGIMET domain verification ====================
# Malaysian SYNOP stations (WMO index -> name, lat, lon). Framework from ogimetdata.py.
OGIMET_STATIONS = {
    48601: ("Bayan Lepas (Penang)", 5.297, 100.277),
    48603: ("Alor Setar", 6.189, 100.398),
    48604: ("Chuping", 6.483, 100.267),
    48615: ("Kota Bharu", 6.167, 102.283),
    48618: ("Kuala Terengganu", 5.383, 103.100),
    48620: ("Sitiawan", 4.217, 100.700),
    48647: ("Subang (Kuala Lumpur)", 3.117, 101.550),
    48650: ("KLIA Sepang", 2.721, 101.708),
    48657: ("Kuantan", 3.783, 103.217),
    48665: ("Melaka", 2.267, 102.250),
    48679: ("Senai (Johor Bharu)", 1.633, 103.667),
    96413: ("Kuching", 1.484, 110.342),
    96420: ("Kapit", 2.017, 112.933),
    96421: ("Sibu", 2.317, 111.833),
    96441: ("Bintulu", 3.170, 113.050),
    96449: ("Miri", 4.333, 113.983),
    96450: ("Limbang", 4.750, 115.017),
    96465: ("Labuan", 5.300, 115.217),
    96467: ("Keningau", 5.350, 116.167),
    96471: ("Kota Kinabalu", 5.933, 116.050),
    96477: ("Kudat", 6.883, 116.833),
    96481: ("Tawau", 4.267, 117.883),
    96491: ("Sandakan", 5.900, 118.067),
}
_OGIMET_CACHE = {}
_COMPASS_DEG = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5,
                "SE": 135, "SSE": 157.5, "S": 180, "SSW": 202.5, "SW": 225,
                "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}


def _wdir_to_deg(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return _COMPASS_DEG.get(str(v).strip().upper())


def _circ_metrics(obs, mod):
    if not obs or len(obs) != len(mod):
        return None, None, 0
    diffs = [((float(m) - float(o) + 180.0) % 360.0 - 180.0) for o, m in zip(obs, mod)]
    n = len(diffs)
    mae = sum(abs(d) for d in diffs) / n
    rmse = (sum(d * d for d in diffs) / n) ** 0.5
    return round(mae, 1), round(rmse, 1), n


def _lin_metrics(obs, mod):
    if not obs or len(obs) != len(mod):
        return None, None, 0
    diffs = [float(m) - float(o) for o, m in zip(obs, mod)]
    n = len(diffs)
    return round(sum(abs(d) for d in diffs) / n, 2), round((sum(d * d for d in diffs) / n) ** 0.5, 2), n


def fetch_ogimet_daily(code, year, month, last_day, ndays, sleep_s=2.0):
    """One station-month of OGIMET daily SYNOP summary via pandas.read_html (table[2]).

    Wind values are retained as knots even though the parsed OGIMET table's
    multi-level heading contains ``Wind (km/h)``.  The project source data were
    confirmed to use knots, and conversion to SI is performed only at pairing.
    """
    import re as _re, time as _t
    key = (int(code), int(year), int(month))
    cached = bounded_cache_get(_OGIMET_CACHE, key)
    if cached is not None:
        return cached
    try:
        import pandas as pd
    except Exception:
        return {"__error__": "pandas/lxml not installed (pip install pandas lxml)."}
    url = (f"https://www.ogimet.com/cgi-bin/gsynres?lang=en&ind={code}"
           f"&ano={year}&mes={month}&day={last_day}&hora=23&min=0&ndays={ndays}")
    try:
        _t.sleep(sleep_s)
        dfs = pd.read_html(url)
        t = dfs[2]
    except Exception as e:
        return {"__error__": f"OGIMET fetch failed ({code} {year}-{int(month):02d}): {e}"}

    def col(a, b):
        try:
            return list(t[(a, b)])
        except Exception:
            try:
                return list(t[a])
            except Exception:
                return None
    dates = col("Date", "Date"); temps = col("Temperature (C)", "Avg")
    wspd = col("Wind (km/h)", "Int."); wdir = col("Wind (km/h)", "Dir.")
    relh = col("Hr. Avg (%)", "Hr. Avg (%)"); prep = col("Prec. (mm)", "Prec. (mm)")
    if not dates:
        return {"__error__": f"OGIMET table format changed for {code}."}

    def num(arr, i):
        if arr is None or i >= len(arr):
            return None
        try:
            return float(str(arr[i]).replace("Tr", "0").strip().split()[0])
        except Exception:
            return None
    out = {}
    for i, dd in enumerate(dates):
        m = _re.search(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", str(dd))
        if m:
            d_, mo_, y_ = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if y_ < 100:
                y_ += 2000
            k = f"{y_:04d}-{mo_:02d}-{d_:02d}"
        else:
            m2 = _re.search(r"(\d{1,2})", str(dd))
            if not m2:
                continue
            k = f"{int(year):04d}-{int(month):02d}-{int(m2.group(1)):02d}"
        out[k] = {"temp": num(temps, i), "wspd_knots": num(wspd, i),
                  "wdir": (_wdir_to_deg(wdir[i]) if wdir and i < len(wdir) else None),
                  "rh": num(relh, i), "precip": num(prep, i)}
    bounded_cache_put(_OGIMET_CACHE, key, out, 8)
    return out


def era5_daily_at_point(month, year, s_dt, run_hours, lat, lon):
    """Daily ERA5 surface verification values from 2-D single-level files only.

    Reads 10 m u/v wind and 2 m temperature. No pressure-level/3-D field is allowed
    into the OGIMET surface comparison.
    """
    start_int = int(s_dt.strftime("%Y%m%d")); days = max(1, int(run_hours) // 24 + 1)
    loc = [{"name": "st", "lat": float(lat), "lon": float(lon)}]
    acc = {}

    def add(times, key, vals):
        for tm, v in zip(times, vals):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv != fv:
                continue
            acc.setdefault(str(tm)[:10], {}).setdefault(key, []).append(fv)
    def _get2d(var):                              # 2-D single-level extraction ONLY (no 3-D)
        mylist, si, ei = months_in_range(start_int, days)
        if len(mylist) > 1:
            return extract_points_multi(mylist, loc, var, si, ei)
        p = find_2d(month, year)
        if not p:
            return [], []
        return extract_points(p, loc, var, start_int, days)
    for var in ("wdir", "t2m"):
        if var not in POINT_CONFIG:
            continue
        try:
            with _LOCK:
                tw, sw = _get2d(var)
            if not sw:
                continue
            if var == "wdir":
                add(tw, "wdir", sw[0].get("wdir", [])); add(tw, "wspd", sw[0].get("wspd", []))
            elif var == "t2m":
                add(tw, "temp", sw[0].get("val", []))
        except Exception:
            continue
    daily = {}
    for dstr, a in acc.items():
        rec = {}
        if "wdir" in a:
            rs = sum(math.sin(math.radians(x)) for x in a["wdir"])
            rc = sum(math.cos(math.radians(x)) for x in a["wdir"])
            rec["wdir"] = math.degrees(math.atan2(rs, rc)) % 360.0
        if "wspd" in a:
            rec["wspd_ms"] = sum(a["wspd"]) / len(a["wspd"])
        if "temp" in a:
            rec["temp"] = sum(a["temp"]) / len(a["temp"])
        daily[dstr] = rec
    return daily


def verify_domain_ogimet(max_stations=10, cover_deg=1.0, sleep_s=2.0):
    """Verify the domain meteorology under the LAST dispersion contour against OGIMET
    station observations. Only the stations that lie under the plume contour and only the
    dates spanned by the run are used. The model side is restricted to ERA5 2-D
    single-level surface fields: 10 m wind and 2 m temperature."""
    import datetime as dt, calendar
    last = _DISP_CACHE.get("last")
    if not last or not last.get("frames"):
        return {"error": "Run a dispersion first (Section 7 / Full Simulation) — need a contour."}
    fields = last["fields"]; frames = last["frames"]
    cells = set()
    for fr in frames:
        for i in range(len(fr["lat"])):
            tot = 0.0
            for fl in fields:
                vv = fr["data"].get(fl)
                if vv is not None and i < len(vv):
                    tot += max(vv[i], 0.0)
            if tot > 0:
                cells.add((round(fr["lat"][i], 2), round(fr["lon"][i], 2)))
    if not cells:
        return {"error": "The last dispersion has no non-zero contour cells."}
    cell_lat = [c[0] for c in cells]; cell_lon = [c[1] for c in cells]
    covered = []
    for code, (nm, la, lo) in OGIMET_STATIONS.items():
        dmin = min(((la - cl) ** 2 + (lo - co) ** 2) ** 0.5 for cl, co in zip(cell_lat, cell_lon))
        if dmin <= cover_deg:
            covered.append({"code": code, "name": nm, "lat": la, "lon": lo,
                            "dist_deg": round(dmin, 2)})
    if not covered:
        return {"error": "No OGIMET station lies under the plume contour "
                f"(nearest > {cover_deg}° away)."}
    covered.sort(key=lambda s: s["dist_deg"]); covered = covered[:int(max_stations)]
    start_ymd = last.get("start_ymd"); hour = int(last.get("hour", 0))
    run_hours = int(last.get("run_hours", 0)); tgt = last.get("tgt", MALAYSIA_TARGET)
    month_name = last.get("month"); year = last.get("year")
    try:
        s_dt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=hour)
    except (ValueError, TypeError):
        return {"error": "Dispersion start time unknown — re-run the dispersion."}
    e_dt = s_dt + dt.timedelta(hours=run_hours)
    win = set(); d = s_dt
    while d <= e_dt:
        win.add(d.strftime("%Y-%m-%d")); d += dt.timedelta(days=1)
    months_needed = sorted(set((int(x[:4]), int(x[5:7])) for x in win))
    rows = []; ao = []; am = []; errors = []
    for st in covered:
        obs = {}
        for (yy, mm) in months_needed:
            ld = calendar.monthrange(yy, mm)[1]
            data = fetch_ogimet_daily(st["code"], yy, mm, ld, ld, sleep_s=sleep_s)
            if isinstance(data, dict) and data.get("__error__"):
                if data["__error__"] not in errors:
                    errors.append(data["__error__"])
                continue
            for k, v in data.items():
                if k in win:
                    obs[k] = v
        mod = era5_daily_at_point(month_name, year, s_dt, run_hours, st["lat"], st["lon"])
        do = []; dm = []; so = []; sm = []; to = []; tm2 = []
        for k, ov in obs.items():
            mv = mod.get(k)
            if not mv:
                continue
            if ov.get("wdir") is not None and mv.get("wdir") is not None:
                do.append(ov["wdir"]); dm.append(mv["wdir"])
            if ov.get("wspd_knots") is not None and mv.get("wspd_ms") is not None:
                so.append(ov["wspd_knots"] * (1852.0 / 3600.0)); sm.append(mv["wspd_ms"])
            if ov.get("temp") is not None and mv.get("temp") is not None:
                to.append(ov["temp"]); tm2.append(mv["temp"])
        wd_mae, wd_rmse, wd_n = _circ_metrics(do, dm)
        ws_mae, ws_rmse, _ = _lin_metrics(so, sm)
        t_mae, t_rmse, _ = _lin_metrics(to, tm2)
        st.update({"n_days": len(obs), "n_match": wd_n,
                   "wdir_mae": wd_mae, "wdir_rmse": wd_rmse,
                   "wspd_rmse": ws_rmse, "temp_rmse": t_rmse})
        rows.append(st)
        ao += do; am += dm
    o_mae, o_rmse, o_n = _circ_metrics(ao, am)
    png = RD.plot_domain_verification(covered, cell_lat, cell_lon, tgt,
                                      target_name=last.get("country", "Malaysia"))
    _DISP_CACHE["verify"] = {"rows": rows, "tag": f"{last.get('name')}_{start_ymd}"}
    return {"ok": True, "stations": rows, "n_stations": len(rows),
            "n_cells": len(cells), "window": [s_dt.strftime("%Y-%m-%d"), e_dt.strftime("%Y-%m-%d")],
            "meteorology_source": "ERA5 2-D single-level: 10 m wind + 2 m temperature",
            "overall_wdir_mae": o_mae, "overall_wdir_rmse": o_rmse, "overall_n": o_n,
            "errors": errors[:4],
            "fig": "data:image/png;base64," + base64.b64encode(png).decode()}


def read_domain_series(path, var, start_date, days):
    cfg = POINT_CONFIG[var]
    is_wind = cfg["kind"] == "windrose"
    need = ["10u", "10v"] if is_wind else [cfg["sn"]]
    scale = cfg["scale"]; offset = cfg["offset"]
    end_date = (start_date + days - 1) if start_date else None
    sumfield = None; cnt = 0
    times = []; series = []; buf = {}
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
            if start_date and d > end_date:
                ec.codes_release(gid); break
            if start_date and d < start_date:
                ec.codes_release(gid); continue
            s = ec.codes_get(gid, "shortName")
            if s not in need:
                ec.codes_release(gid); continue
            Ni = ec.codes_get(gid, "Ni"); Nj = ec.codes_get(gid, "Nj")
            field = ec.codes_get_values(gid).reshape(Nj, Ni)
            ec.codes_release(gid)
            stamp = stamp_label(d, t)
            if is_wind:
                buf.setdefault(stamp, {})[s] = field
                if "10u" in buf[stamp] and "10v" in buf[stamp]:
                    fld = np.sqrt(buf[stamp]["10u"]**2 + buf[stamp]["10v"]**2)
                    del buf[stamp]
                else:
                    continue
            else:
                fld = field * scale + offset
            times.append(stamp)
            series.append(float(np.nanmean(fld)))
            sumfield = fld.copy() if sumfield is None else sumfield + fld
            cnt += 1
    mean_field = (sumfield / cnt) if cnt else np.array([[np.nan]])
    return times, np.array(series), mean_field


def read_domain_circular(path, start_date, days):
    """Circular mean & R arah angin 10m atas domain (ruang + masa)."""
    end_date = (start_date + days - 1) if start_date else None
    sum_sin = 0.0; sum_cos = 0.0; n = 0; buf = {}
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            d = ec.codes_get(gid, "validityDate"); t = ec.codes_get(gid, "validityTime")
            if start_date and d > end_date:
                ec.codes_release(gid); break
            if start_date and d < start_date:
                ec.codes_release(gid); continue
            s = ec.codes_get(gid, "shortName")
            if s not in ("10u", "10v"):
                ec.codes_release(gid); continue
            Ni = ec.codes_get(gid, "Ni"); Nj = ec.codes_get(gid, "Nj")
            field = ec.codes_get_values(gid).reshape(Nj, Ni)
            ec.codes_release(gid)
            stamp = stamp_label(d, t)
            b = buf.setdefault(stamp, {}); b[s] = field
            if "10u" in b and "10v" in b:
                u = b["10u"]; v = b["10v"]; del buf[stamp]
                wdir = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
                th = np.deg2rad(wdir); fin = np.isfinite(th)
                sum_sin += float(np.sum(np.sin(th[fin])))
                sum_cos += float(np.sum(np.cos(th[fin])))
                n += int(fin.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    C = sum_cos / n; S = sum_sin / n; R = math.hypot(C, S)
    mean_from = (math.degrees(math.atan2(S, C)) + 360.0) % 360.0
    return round(mean_from, 2), round(R, 4), n


# ============================ RENDER PETA / PLOT ============================
def _qk():
    return {"transform": ccrs.PlateCarree()} if HAS_CARTOPY else {}


def _draw_landsea(ax):
    p = os.path.join(BASE_DIR, "point_data", "map_landsea.json")
    if not os.path.exists(p):
        return
    try:
        m = json.load(open(p, encoding="utf-8"))
        arr = np.array([[1 if c == "1" else 0 for c in r] for r in m["rows"]])
        lons = np.linspace(m["lon_left"], m["lon_right"], m["nlon"])
        lats = np.linspace(m["lat_top"], m["lat_bot"], m["nlat"])
        ax.contour(lons, lats, arr, levels=[0.5], colors="black", linewidths=0.8, zorder=5)
    except Exception:
        pass


def _basemap(ax, lons, lats):
    ext = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
    if HAS_CARTOPY:
        ax.set_extent(ext, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN, facecolor="#e0f7fa", zorder=0)
        ax.add_feature(cfeature.LAND, facecolor="#f0f0f0", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=1.1, edgecolor="black", zorder=5)
        ax.add_feature(cfeature.BORDERS, alpha=0.7, edgecolor="black", zorder=5)
    else:
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        _draw_landsea(ax); ax.grid(True, alpha=0.25)
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")


def _domain_region_ring(lat0, lon0, radius_km, n=181):
    radius = max(1.0, float(radius_km)) / 6371.0
    lat1 = math.radians(float(lat0)); lon1 = math.radians(float(lon0))
    bearing = np.radians(np.linspace(0.0, 360.0, n))
    lat2 = np.arcsin(np.sin(lat1) * math.cos(radius) +
                     np.cos(lat1) * math.sin(radius) * np.cos(bearing))
    lon2 = lon1 + np.arctan2(np.sin(bearing) * math.sin(radius) * np.cos(lat1),
                             math.cos(radius) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 540.0) % 360.0 - 180.0


def _draw_domain_overlays(ax, overlays=None):
    """Overlay an NPP radius region and/or receptor-country analysis region."""
    overlays = overlays or {}
    drew = False
    npps = overlays.get("npps") or ([overlays["npp"]] if overlays.get("npp") else [])
    palette = ["#ff1493", "#00b8d9", "#7c4dff", "#ff6d00", "#00a152", "#d50000",
               "#2962ff", "#c51162", "#00c853", "#aa00ff", "#ffab00", "#304ffe"]
    for ni, npp in enumerate(npps[:12]):
        colour = palette[ni % len(palette)]
        lat = float(npp["lat"]); lon = float(npp["lon"])
        radius = max(10.0, min(float(npp.get("radius_km", 250.0)), 2500.0))
        ring_lat, ring_lon = _domain_region_ring(lat, lon, radius)
        ax.fill(ring_lon, ring_lat, facecolor=colour, edgecolor=colour,
                alpha=.12, linewidth=1.8, zorder=6, **_qk())
        ax.plot(ring_lon, ring_lat, color=colour, linewidth=1.9,
                linestyle="--", zorder=7, **_qk())
        # Two-layer star remains visible over both light land and dark contours.
        ax.scatter([lon], [lat], s=260, marker="*", c="#101418",
                   edgecolors="white", linewidths=1.8, zorder=9, **_qk())
        ax.scatter([lon], [lat], s=145, marker="*", c=colour,
                   edgecolors="white", linewidths=.75, zorder=10,
                   label=f"{npp.get('name', 'NPP')} ({radius:.0f} km region)", **_qk())
        ax.text(lon, lat, "  " + str(npp.get("name", "NPP")), fontsize=7.5,
                fontweight="bold", color="#101418", va="bottom", zorder=11,
                bbox=dict(boxstyle="round,pad=.18", fc="white", ec=colour, alpha=.88),
                **_qk())
        drew = True
    receptor = overlays.get("receptor")
    if receptor and receptor.get("bbox"):
        la0, la1, lo0, lo1 = receptor["bbox"]
        xx = [lo0, lo1, lo1, lo0, lo0]; yy = [la0, la0, la1, la1, la0]
        country = receptor.get("country", "Receptor")
        ax.fill(xx, yy, facecolor="#ff0000", edgecolor="#d00000", alpha=.22,
                linewidth=2.6, zorder=6, **_qk())
        ax.plot(xx, yy, color="#e00000", linewidth=2.6, linestyle="-",
                zorder=7, label=f"{country} receptor region", **_qk())
        capital = receptor.get("capital")
        if capital:
            ax.scatter([capital[1]], [capital[0]], s=115, marker="^", c="white",
                       edgecolors="#d00000", linewidths=1.7, zorder=9,
                       label=f"{country} capital", **_qk())
        drew = True
    if drew:
        ax.legend(loc="upper right", fontsize=7.2, framealpha=.92,
                  facecolor="white", edgecolor="#b9c6cf")


def render_lapse_stability_map_at(date, time, overlays=None):
    """Categorical domain map derived from the environmental lapse-rate formula."""
    with _LOCK:
        data = read_lapse_stability_domain(date, time)
    if not data:
        return None
    lats, lons = data["lats"], data["lons"]
    lapse = data["lapse"]; stability = data["stability"]
    cmap = ListedColormap(["#526fa8", "#2e9e5b", "#e0a94e", "#c94b40"])
    cmap.set_bad((0, 0, 0, 0))
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    fig = plt.figure(figsize=(11, 7.4))
    ax = plt.axes(projection=ccrs.PlateCarree()) if HAS_CARTOPY else plt.axes()
    _basemap(ax, lons, lats)
    field = np.ma.masked_invalid(stability)
    cf = ax.contourf(lons, lats, field, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
                     cmap=cmap, norm=norm, zorder=1, **_qk())
    finite = np.isfinite(lapse)
    if np.any(finite):
        lo = float(np.nanmin(lapse)); hi = float(np.nanmax(lapse))
        contour_levels = [v for v in (0.0, 5.5, 9.8) if lo < v < hi]
        if contour_levels:
            cs = ax.contour(lons, lats, lapse, levels=contour_levels,
                            colors="black", linewidths=0.55, alpha=0.55, zorder=3, **_qk())
            ax.clabel(cs, fmt=lambda v: f"{v:g} K/km", fontsize=6, inline=True)
    u10, v10 = data.get("u10"), data.get("v10")
    if u10 is not None and v10 is not None and np.shape(u10) == np.shape(stability):
        sh = (slice(None, None, 10), slice(None, None, 10))
        ax.quiver(lons[sh[1]], lats[sh[0]], u10[sh], v10[sh], color="#253440",
                  scale=400, width=0.0012, alpha=0.45, zorder=4, **_qk())
    _draw_domain_overlays(ax, overlays)
    cb = plt.colorbar(cf, ax=ax, orientation="vertical", pad=0.03, aspect=35,
                      ticks=[0, 1, 2, 3])
    cb.ax.set_yticklabels(["Very stable / inversion\nΓ < 0",
                           "Stable\n0 ≤ Γ < 5.5",
                           "Near-neutral\n5.5 ≤ Γ < 9.8",
                           "Unstable\nΓ ≥ 9.8"])
    cb.set_label("Atmospheric stability from environmental lapse rate Γ (K/km)")

    nvalid = int(np.isfinite(stability).sum())
    counts = [int(np.sum(stability == i)) for i in range(4)]
    pct = [(100.0 * n / nvalid if nvalid else 0.0) for n in counts]
    summary = (f"Domain: inversion {pct[0]:.1f}% | stable {pct[1]:.1f}% | "
               f"near-neutral {pct[2]:.1f}% | unstable {pct[3]:.1f}%")
    ax.set_title("ERA5 Domain Atmospheric Stability — Environmental Lapse Rate\n"
                 + f"{stamp_label(date, time)} UTC | {summary}", fontsize=11)
    ax.text(0.01, 0.015,
            "Γ = (Tlower − Tupper) / (zupper − zlower) × 1000 K/km\n"
            "Lower level: first pressure level above local surface; upper: closest to +1.5 km",
            transform=ax.transAxes, fontsize=7.2, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#80909a", alpha=0.88),
            zorder=8)
    fig.tight_layout()
    return _png(fig)


def render_bulk_richardson_map_at(date, time, overlays=None):
    """Continuous domain map of vectorised bulk Richardson number Ri_b."""
    with _LOCK:
        data = read_bulk_richardson_domain(date, time)
    if not data:
        return None
    lats, lons, ri = data["lats"], data["lons"], data["ri"]
    finite = np.isfinite(ri)
    if not np.any(finite):
        return None
    fig = plt.figure(figsize=(11, 7.4))
    ax = plt.axes(projection=ccrs.PlateCarree()) if HAS_CARTOPY else plt.axes()
    _basemap(ax, lons, lats)
    field = np.ma.masked_invalid(ri)
    norm = SymLogNorm(linthresh=0.25, linscale=1.0, vmin=-50.0, vmax=50.0,
                      base=10, clip=True)
    cf = ax.pcolormesh(lons, lats, field, cmap="RdYlBu", norm=norm,
                       shading="auto", zorder=1, **_qk())
    cs = ax.contour(lons, lats, field, levels=[0.0, 0.25],
                    colors=["#7f1d1d", "#14532d"], linestyles=["--", "-"],
                    linewidths=[0.8, 1.15], zorder=3, **_qk())
    ax.clabel(cs, fmt={0.0: "Ri=0", 0.25: "Ri=0.25"}, fontsize=6.5, inline=True)
    u10, v10 = data.get("u10"), data.get("v10")
    if u10 is not None and v10 is not None and np.shape(u10) == np.shape(ri):
        sh = (slice(None, None, 10), slice(None, None, 10))
        ax.quiver(lons[sh[1]], lats[sh[0]], u10[sh], v10[sh], color="#253440",
                  scale=400, width=0.0012, alpha=0.42, zorder=4, **_qk())
    _draw_domain_overlays(ax, overlays)
    cb = plt.colorbar(cf, ax=ax, orientation="vertical", pad=0.03, aspect=35)
    cb.set_ticks([-50, -10, -2, -0.25, 0, 0.25, 2, 10, 50])
    cb.set_label("Bulk Richardson number Riᵦ (dimensionless)")

    vals = ri[finite]
    n = vals.size
    unstable = 100.0 * float(np.count_nonzero(vals < 0.0)) / n
    turbulent = 100.0 * float(np.count_nonzero((vals >= 0.0) & (vals < 0.25))) / n
    stable = 100.0 * float(np.count_nonzero(vals >= 0.25)) / n
    summary = (f"unstable Ri<0: {unstable:.1f}% | turbulent 0≤Ri<0.25: "
               f"{turbulent:.1f}% | stable Ri≥0.25: {stable:.1f}%")
    ax.set_title("ERA5 Domain Bulk Richardson Number\n"
                 + f"{stamp_label(date, time)} UTC | {summary}", fontsize=11)
    ax.text(0.01, 0.015,
            "Riᵦ = (g/θ̄) · Δθ·Δz / [(Δu)² + (Δv)²]\n"
            f"Lower: first pressure level above surface; upper: closest to +{data['dz_target_m']:.0f} m",
            transform=ax.transAxes, fontsize=7.2, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#80909a", alpha=0.88),
            zorder=8)
    fig.tight_layout()
    return _png(fig)


def render_map(month, year, var, ts_index, start_date, days):
    path = find_2d(month, year)
    if not path:
        return None
    with _LOCK:
        stamps = period_timestamps(path, start_date, days)
        if not stamps:
            return None
        ts_index = max(0, min(ts_index, len(stamps) - 1))
        date, time = stamps[ts_index]
    if var == "stability":
        return render_lapse_stability_map_at(date, time)
    if var == "bulk_ri":
        return render_bulk_richardson_map_at(date, time)
    cfg = MAP_CONFIG[var]
    with _LOCK:
        lats, lons, val, u10, v10 = read_map_fields(path, cfg["sn"], date, time)
    if val is None:
        return None
    val = val * cfg["scale"] + cfg["offset"]
    fig = plt.figure(figsize=(11, 7))
    ax = plt.axes(projection=ccrs.PlateCarree()) if HAS_CARTOPY else plt.axes()
    _basemap(ax, lons, lats)
    cf = ax.contourf(lons, lats, val, levels=cfg["levels"], cmap=cfg["cmap"],
                     extend="both", zorder=1, **_qk())
    if u10 is not None and v10 is not None:
        sh = (slice(None, None, 8), slice(None, None, 8))
        ax.quiver(lons[sh[1]], lats[sh[0]], u10[sh], v10[sh], color="black",
                  scale=350, width=0.001, alpha=0.5, zorder=4, **_qk())
        sl = (slice(None, None, 15), slice(None, None, 25))
        ax.quiver(lons[sl[1]], lats[sl[0]], u10[sl], v10[sl], color="blue",
                  scale=180, width=0.005, headwidth=4, zorder=6, **_qk())
    cb = plt.colorbar(cf, ax=ax, orientation="vertical", pad=0.03, aspect=38)
    cb.set_label(cfg["label"])
    ax.set_title(f"ERA5 {cfg['label']} & Wind Flow: {stamp_label(date,time)} UTC", fontsize=12)
    return _png(fig)


def grib_for_date(date_int):
    y = date_int // 10000; m = (date_int // 100) % 100
    mn = MONTHS[m - 1]
    return find_2d(mn, y), mn, y


def enumerate_map_times(start_yyyymmdd, hour, days, data_kind="2d"):
    """Senarai cap masa 3-jam dari start (jam) untuk `days` hari, merentas
    beberapa bulan; hanya masukkan yang failnya wujud. Stability requests use
    ``data_kind='3d'`` so the slider reflects pressure-level availability."""
    import datetime as dt
    try:
        sdt = dt.datetime.strptime(str(start_yyyymmdd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return []
    end = sdt + dt.timedelta(days=int(days))
    out = []; seen_missing = set()
    t = sdt
    while t < end:
        di = int(t.strftime("%Y%m%d")); ti = t.hour * 100
        if str(data_kind).lower() == "3d":
            path = find_3d(MONTHS[t.month - 1], t.year)
        else:
            path, _, _ = grib_for_date(di)
        if path:
            out.append((di, ti))
        t += dt.timedelta(hours=3)
    return out


_PRECIP_LEVELS = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0])
_PRECIP_CMAP = ListedColormap([
    "#e8f6ff", "#b9e3ee", "#79c9d4", "#38a9c2",
    "#1f78b4", "#225ea8", "#fec44f", "#e31a1c",
], name="academic_precipitation")
_PRECIP_CMAP.set_under((1, 1, 1, 0))
_PRECIP_CMAP.set_over("#8e0152")
_PRECIP_CMAP.set_bad((1, 1, 1, 0))
_PRECIP_NORM = BoundaryNorm(_PRECIP_LEVELS, _PRECIP_CMAP.N)


def _map_gridlines(ax):
    """Add quiet geographic coordinates without obscuring the scalar field."""
    if not HAS_CARTOPY:
        ax.grid(True, color="#71808a", linewidth=.35, alpha=.35)
        return
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=.35, color="#6c7880", alpha=.38,
                      linestyle=":", zorder=2)
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 7.2, "color": "#34434d"}
    gl.ylabel_style = {"size": 7.2, "color": "#34434d"}


def _missing_map_panel(ax, date, time):
    ax.set_facecolor("#f3f5f6")
    ax.text(.5, .56, "Map unavailable", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#8f2630",
            transform=ax.transAxes)
    ax.text(.5, .43, stamp_label(int(date), int(time)) + " UTC",
            ha="center", va="center", fontsize=9, color="#536872",
            transform=ax.transAxes)
    if HAS_CARTOPY:
        ax.set_global()
    else:
        ax.axis("off")


def _plot_precipitation_domain_panel(ax, lats, lons, precipitation_mm,
                                     u10=None, v10=None, overlays=None,
                                     panel_title=None, show_wind_key=False):
    """Draw a publication-oriented precipitation panel on an existing axis.

    The dry background is deliberately left unfilled, one shared discrete
    scale is used across dates, and only a restrained subset of wind arrows is
    drawn.  This avoids the dark low-rain colours and vector saturation that
    previously hid the geographic structure of the rainfall field.
    """
    field = np.asarray(precipitation_mm, dtype=float)
    _basemap(ax, np.asarray(lons), np.asarray(lats))
    masked = np.ma.masked_where(~np.isfinite(field) | (field < .1), field)
    cf = ax.contourf(lons, lats, masked, levels=_PRECIP_LEVELS,
                     cmap=_PRECIP_CMAP, norm=_PRECIP_NORM, extend="both",
                     antialiased=True, zorder=1, **_qk())

    valid_mask = np.isfinite(field)
    finite = field[valid_mask]
    wet = finite[finite >= .1]
    # Area weighting matters across this wide latitude range; an unweighted
    # cell count would over-represent the northern rows of a regular lat/lon grid.
    lat_values = np.asarray(lats, dtype=float)
    if lat_values.ndim == 1 and field.shape[0] == lat_values.size:
        area_weights = np.broadcast_to(
            np.maximum(np.cos(np.deg2rad(lat_values)), 0.0)[:, None], field.shape)
        denom = float(np.sum(area_weights[valid_mask]))
        wet_fraction = (100.0 * float(np.sum(area_weights[valid_mask & (field >= .1)])) /
                        denom) if denom > 0.0 else 0.0
    else:
        wet_fraction = (100.0 * wet.size / finite.size) if finite.size else 0.0
    p95 = float(np.nanpercentile(wet, 95)) if wet.size else 0.0
    maximum = float(np.nanmax(wet)) if wet.size else 0.0

    if wet.size:
        available = [level for level in (1.0, 5.0, 20.0)
                     if float(np.nanmin(wet)) < level < maximum]
        if available:
            cs = ax.contour(lons, lats, field, levels=available,
                            colors="#27343b", linewidths=[.45, .65, .9][:len(available)],
                            alpha=.66, zorder=3, **_qk())
            ax.clabel(cs, fmt=lambda x: f"{x:g} mm", fontsize=6.3,
                      inline=True, inline_spacing=2)

    quiver = None
    if (u10 is not None and v10 is not None and
            np.shape(u10) == np.shape(field) and np.shape(v10) == np.shape(field)):
        ny, nx = field.shape
        sy = max(1, int(math.ceil(ny / 13.0)))
        sx = max(1, int(math.ceil(nx / 24.0)))
        sh = (slice(None, None, sy), slice(None, None, sx))
        quiver = ax.quiver(np.asarray(lons)[sh[1]], np.asarray(lats)[sh[0]],
                           np.asarray(u10)[sh], np.asarray(v10)[sh],
                           color="#132a38", scale=365, width=.00245,
                           headwidth=4.15, headlength=5.15,
                           headaxislength=4.65, alpha=.90,
                           zorder=4, **_qk())
        if show_wind_key:
            ax.quiverkey(quiver, .88, -.08, 10, "10 m s⁻¹",
                         labelpos="E", coordinates="axes", fontproperties={"size": 7.5})

    _draw_domain_overlays(ax, overlays)
    _map_gridlines(ax)
    if panel_title:
        ax.set_title(panel_title, fontsize=9.5, fontweight="bold", pad=5)
    ax.text(.012, .018,
            f"Wet-domain area: {wet_fraction:.1f}%  |  wet-grid P95: {p95:.1f} mm  |  max: {maximum:.1f} mm",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0,
            color="#18242b", zorder=8,
            bbox=dict(boxstyle="round,pad=.22", fc="white", ec="#71808a",
                      lw=.55, alpha=.87))
    return cf, quiver


def render_map_at(var, date, time, overlays=None):
    """Render satu peta pada (date,time) - pilih fail GRIB ikut bulan cap masa itu."""
    if var == "stability":
        return render_lapse_stability_map_at(date, time, overlays=overlays)
    if var == "bulk_ri":
        return render_bulk_richardson_map_at(date, time, overlays=overlays)
    path, month, year = grib_for_date(date)
    if not path:
        return None
    cfg = MAP_CONFIG[var]
    with _LOCK:
        lats, lons, val, u10, v10 = read_map_fields(path, cfg["sn"], date, time)
    if val is None:
        return None
    val = val * cfg["scale"] + cfg["offset"]
    if var == "tp":
        fig = plt.figure(figsize=(12.2, 7.4), dpi=135, facecolor="white")
        ax = (plt.axes(projection=ccrs.PlateCarree()) if HAS_CARTOPY
              else plt.axes())
        cf, _ = _plot_precipitation_domain_panel(
            ax, lats, lons, val, u10, v10, overlays=overlays,
            panel_title=(f"{_season_for_date(date)} | "
                         f"{stamp_label(date, time)} UTC"),
            show_wind_key=True)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=.075,
                          fraction=.055, aspect=55,
                          ticks=_PRECIP_LEVELS)
        cb.set_label("Accumulated precipitation represented by the ERA5 field (mm)")
        ax.set_title("ERA5 precipitation field and 10 m wind\n" + ax.get_title(),
                     fontsize=12, fontweight="bold", pad=9)
        fig.text(.5, .018,
                 "Dry grid cells (<0.1 mm) are unshaded; isohyets show 1, 5 and 20 mm.",
                 ha="center", va="bottom", fontsize=8.5, color="#3f4c55")
        fig.subplots_adjust(left=.055, right=.985, top=.90, bottom=.15)
        return _png(fig)
    fig = plt.figure(figsize=(11, 7))
    ax = plt.axes(projection=ccrs.PlateCarree()) if HAS_CARTOPY else plt.axes()
    _basemap(ax, lons, lats)
    cf = ax.contourf(lons, lats, val, levels=cfg["levels"], cmap=cfg["cmap"],
                     extend="both", zorder=1, **_qk())
    if u10 is not None and v10 is not None:
        sh = (slice(None, None, 8), slice(None, None, 8))
        ax.quiver(lons[sh[1]], lats[sh[0]], u10[sh], v10[sh], color="black",
                  scale=350, width=0.001, alpha=0.5, zorder=4, **_qk())
        sl = (slice(None, None, 15), slice(None, None, 25))
        ax.quiver(lons[sl[1]], lats[sl[0]], u10[sl], v10[sl], color="blue",
                  scale=180, width=0.005, headwidth=4, zorder=6, **_qk())
    _draw_domain_overlays(ax, overlays)
    cb = plt.colorbar(cf, ax=ax, orientation="vertical", pad=0.03, aspect=38)
    cb.set_label(cfg["label"])
    ax.set_title(f"ERA5 {cfg['label']} & 10 m Wind: {stamp_label(date,time)} UTC", fontsize=12)
    return _png(fig)


def render_map_tiles(var, stamps, columns=2, overlays=None):
    """Render selected domain-map timestamps as a configurable tiled figure.

    Each tile reuses ``render_map_at`` so scalar, stability and Bulk-Ri maps keep
    exactly the same legend, wind vectors and map styling as the single-date
    view. Missing timestamps are retained as labelled placeholder tiles instead
    of shifting the remaining dates into the wrong positions.
    """
    selected = list(stamps or [])[:12]
    if not selected:
        return None
    columns = max(1, min(int(columns), 4, len(selected)))
    rows = int(math.ceil(len(selected) / float(columns)))
    if var == "tp":
        subplot_kw = ({"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {})
        fig, axes = plt.subplots(rows, columns,
                                 figsize=(7.2 * columns, 4.75 * rows), dpi=135,
                                 squeeze=False, facecolor="white",
                                 subplot_kw=subplot_kw)
        rendered = 0; cf = None
        letters = "abcdefghijklmnopqrstuvwxyz"
        for idx, (date, time) in enumerate(selected):
            ax = axes.flat[idx]
            path, _, _ = grib_for_date(int(date))
            if not path:
                _missing_map_panel(ax, date, time)
                continue
            try:
                with _LOCK:
                    lats, lons, val, u10, v10 = read_map_fields(
                        path, MAP_CONFIG["tp"]["sn"], int(date), int(time))
            except Exception:
                val = None
            if val is None:
                _missing_map_panel(ax, date, time)
                continue
            val = val * MAP_CONFIG["tp"]["scale"] + MAP_CONFIG["tp"]["offset"]
            title = (f"({letters[idx]}) {_season_for_date(date)} | "
                     f"{stamp_label(int(date), int(time))} UTC")
            cf, _ = _plot_precipitation_domain_panel(
                ax, lats, lons, val, u10, v10, overlays=overlays,
                panel_title=title, show_wind_key=(rendered == 0))
            rendered += 1
        for ax in axes.flat[len(selected):]:
            ax.set_visible(False)
        if not rendered or cf is None:
            plt.close(fig)
            return None
        # One fixed, shared scale makes seasonal panels directly comparable and
        # avoids the repeated colour bars that previously compressed every map.
        cax = fig.add_axes([.925, .15, .014, .70])
        cb = fig.colorbar(cf, cax=cax, orientation="vertical",
                          ticks=_PRECIP_LEVELS, extend="both")
        cb.set_label("Accumulated precipitation represented by the ERA5 field (mm)")
        fig.suptitle("ERA5 precipitation field and 10 m wind",
                     fontsize=15, fontweight="bold", color="#152430", y=.982)
        fig.text(.5, .018,
                 "Dry grid cells (<0.1 mm) are unshaded; isohyets show 1, 5 and 20 mm. "
                 "Panel statistics are calculated from the displayed domain.",
                 ha="center", va="bottom", fontsize=8.5, color="#3f4c55")
        fig.subplots_adjust(left=.045, right=.905, bottom=.065, top=.91,
                            wspace=.08, hspace=.16)
        return _png(fig)
    fig, axes = plt.subplots(rows, columns,
                             figsize=(7.0 * columns, 4.8 * rows), dpi=120,
                             squeeze=False, facecolor="white")
    rendered = 0
    for idx, (date, time) in enumerate(selected):
        ax = axes.flat[idx]
        try:
            png = render_map_at(var, int(date), int(time), overlays=overlays)
        except Exception:
            png = None
        if png:
            ax.imshow(plt.imread(io.BytesIO(png), format="png"))
            rendered += 1
        else:
            ax.set_facecolor("#f3f5f6")
            ax.text(.5, .56, "Map unavailable", ha="center", va="center",
                    fontsize=12, fontweight="bold", color="#8f2630",
                    transform=ax.transAxes)
            ax.text(.5, .43, stamp_label(int(date), int(time)) + " UTC",
                    ha="center", va="center", fontsize=10, color="#536872",
                    transform=ax.transAxes)
        ax.axis("off")
    for ax in axes.flat[len(selected):]:
        ax.axis("off")
    label = MAP_CONFIG.get(var, {}).get("label", var)
    fig.suptitle(f"ERA5 Domain Map Tiled Layout — {label}\n"
                 f"{len(selected)} selected time(s), {columns} tile(s) per row",
                 fontsize=15, fontweight="bold", color="#152430", y=.995)
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.95, wspace=.025, hspace=.08)
    return _png(fig) if rendered else None


def render_lines(times, series, locs, var):
    cfg = POINT_CONFIG[var]
    x = np.array([np.datetime64(t.replace(" ", "T")) for t in times])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    n_out = 0
    for i, loc in enumerate(locs):
        cleaned, rejected = filter_weather_outliers(series[i]["val"], var)
        n_out += int(rejected.sum())
        ax.plot(x, cleaned, marker="o", markersize=3, linewidth=1.4, label=loc["name"])
    ax.set_title(f"{cfg['label']} - {len(locs)} lokasi\n"
                 f"Robust outlier filter: {n_out} point(s) removed")
    ax.set_xlabel("Masa (UTC)"); ax.set_ylabel(f"{cfg['label']} ({cfg['unit']})")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    fig.autofmt_xdate(rotation=30); fig.tight_layout()
    return _png(fig)


def _draw_windrose(ax, wspd, wdir, title):
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    finite = wspd[np.isfinite(wspd)]
    if finite.size == 0:
        ax.text(0.5, 0.5, "Tiada data", transform=ax.transAxes, ha="center"); return
    max_speed = max(2.0, float(np.nanmax(finite)))
    base = np.array([0, 2, 4, 6, 8, 10, 15, 20, 30], dtype=float)
    bins = base[base < max_speed]; bins = np.append(bins, [max_speed + 0.001])
    if len(bins) < 3:
        bins = np.array([0, max_speed/2.0, max_speed + 0.001])
    edges = np.linspace(0, 360, 17)
    valid = np.isfinite(wspd) & np.isfinite(wdir)
    sp = wspd[valid]; di = wdir[valid] % 360.0
    counts = np.zeros((len(bins)-1, len(edges)-1))
    for k in range(len(bins)-1):
        mask = (sp >= bins[k]) & (sp < bins[k+1])
        h, _ = np.histogram(di[mask], bins=edges); counts[k, :] = h
    tot = counts.sum()
    if tot > 0:
        counts = counts / tot * 100.0
    theta = np.deg2rad((edges[:-1] + edges[1:]) / 2.0)
    width = np.deg2rad(360.0/(len(edges)-1)) * 0.92
    bottom = np.zeros(len(theta))
    colors = plt.cm.viridis(np.linspace(0.18, 0.92, counts.shape[0]))
    for k in range(counts.shape[0]):
        ax.bar(theta, counts[k], width=width, bottom=bottom, color=colors[k],
               edgecolor="white", linewidth=0.4, label=f"{bins[k]:.0f}-{bins[k+1]:.0f}")
        bottom += counts[k]
    ax.set_title(title, fontsize=10)


def render_windrose(times, series, locs):
    n = len(locs); cols = min(n, 3); rows = int(np.ceil(n/cols))
    fig = plt.figure(figsize=(4.6*cols, 4.6*rows))
    for i, loc in enumerate(locs):
        ax = fig.add_subplot(rows, cols, i+1, projection="polar")
        _draw_windrose(ax, series[i]["wspd"], series[i]["wdir"],
                       f"{loc['name']}\nLat {loc['lat']:.2f}, Lon {loc['lon']:.2f}")
        if i == 0:
            ax.legend(title="m/s", loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=7)
    fig.suptitle("Windrose 10 m - " + ", ".join(l["name"] for l in locs), fontsize=12)
    fig.tight_layout()
    return _png(fig)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ============================ GEOSTAT ============================
def _series_by_loc(series, var):
    if POINT_CONFIG[var]["kind"] == "windrose":
        return [s["wspd"] for s in series]
    return [s["val"] for s in series]


def compute_geostat(month, year, var, start_date, days, locs):
    if not locs:
        return None
    mylist, start_int, end_int = months_in_range(start_date, days)
    multi = len(mylist) > 1
    path = find_2d(month, year)
    if var not in STABILITY_POINT_VARS and not multi and not path:
        return None
    names = [l["name"] for l in locs]
    if var in PROFILE_DERIVED_VARS:
        if any(find_3d(mon, yr) is None or find_2d(mon, yr) is None
               for mon, yr in mylist):
            return None
        with _LOCK:
            times, series, nfiles, humidity_source = extract_profile_derived_points_multi(
                mylist, locs, var, start_int, end_int)
        if not times:
            return None
        raw_sbl = [item["val"] for item in series]
        sbl = []; outlier_counts = []
        for values in raw_sbl:
            cleaned, rejected = filter_weather_outliers(values, var)
            sbl.append(cleaned); outlier_counts.append(int(rejected.sum()))
        cfg = POINT_CONFIG[var]
        res = GEO.analyze(times, sbl, names, cfg["label"], cfg["unit"])
        res["meta"].update({
            "outliers_removed": int(sum(outlier_counts)),
            "outliers_by_location": dict(zip(names, outlier_counts)),
            "domain_outliers_removed": 0,
            "source": f"ERA5 2-D + 3-D ({nfiles} monthly file(s))",
            "humidity_source": humidity_source,
            "formula": ("VC = mean(sqrt(u^2+v^2) within PBL) * PBLH"
                        if var == "ventilation_coefficient" else
                        "IVT = sqrt[(1/g integral(q*u dp))^2 + (1/g integral(q*v dp))^2], surface-300 hPa"),
        })
        return {"circular": False, "result": res, "times": times,
                "series_by_loc": sbl, "raw_series_by_loc": raw_sbl,
                "names": names, "label": cfg["label"], "unit": cfg["unit"],
                "domain_series": []}
    if var in STABILITY_POINT_VARS:
        if any(find_3d(mon, yr) is None for mon, yr in mylist):
            return None
        with _LOCK:
            times, series, domain, nfiles = extract_stability_points_multi(
                mylist, locs, var, start_int, end_int, include_domain=True)
        if not times:
            return None
        raw_sbl = [s["val"] for s in series]
        sbl = []; outlier_counts = []
        for values in raw_sbl:
            cleaned, rejected = filter_weather_outliers(values, var)
            sbl.append(cleaned); outlier_counts.append(int(rejected.sum()))
        dser, domain_rejected = filter_weather_outliers(domain["series"], var)
        cfg = POINT_CONFIG[var]
        res = GEO.analyze(times, sbl, names, cfg["label"], cfg["unit"],
                          domain={"mean_field": domain["mean_field"],
                                  "domain_mean_series": dser,
                                  "times": domain["times"]})
        res["meta"].update({"outliers_removed": int(sum(outlier_counts)),
                            "outliers_by_location": dict(zip(names, outlier_counts)),
                            "domain_outliers_removed": int(domain_rejected.sum()),
                            "source": f"ERA5 3-D ({nfiles} monthly file(s))"})
        pack = {"circular": False, "result": res, "times": times,
                "series_by_loc": sbl, "raw_series_by_loc": raw_sbl,
                "names": names, "label": cfg["label"],
                "unit": cfg["unit"], "domain_series": dser.tolist()}
        if var == "bulk_ri":
            # Pair Ri with the measured mixing depth at identical timestamps;
            # no synthetic continuous confinement score is invented.
            with _LOCK:
                blh_times, blh_series = extract_points_multi(
                    mylist, locs, "blh", start_int, end_int)
            if blh_times and blh_series:
                diagnostic = stability_pblh_diagnostic(
                    times, sbl, blh_times, blh_series, names)
                res["stability_pblh"] = {
                    "rows": diagnostic["rows"],
                    "thresholds": diagnostic["thresholds"]}
                pack["stability_pblh"] = diagnostic
        return pack
    if var == "wdir":
        # ARAH ANGIN -> analisis circular (auto-tarik wspd sekali)
        with _LOCK:
            if multi:
                times, series = extract_points_multi(mylist, locs, "wdir", start_int, end_int)
                dmean, dR, dn = read_domain_circular_multi(mylist, start_int, end_int)
            else:
                times, series = extract_points(path, locs, "wdir", start_date, days)
                dmean, dR, dn = read_domain_circular(path, start_date, days)
        wdir_by = []; wspd_by = []; outlier_counts = []
        for s in series:
            spd, rejected = filter_weather_outliers(s["wspd"], "wspd")
            direction = np.asarray(s["wdir"], float).copy()
            direction[rejected] = np.nan
            wdir_by.append(direction); wspd_by.append(spd)
            outlier_counts.append(int(rejected.sum()))
        coords = [(l["lat"], l["lon"]) for l in locs]
        res = GEO.analyze_circular(times, wdir_by, wspd_by, names, coords,
                                   MALAYSIA_TARGET,
                                   domain={"mean_from": dmean, "R": dR, "n": dn})
        res.setdefault("meta", {})["outliers_removed"] = int(sum(outlier_counts))
        res["meta"]["outliers_by_location"] = dict(zip(names, outlier_counts))
        return {"circular": True, "result": res, "times": times,
                "wdir_by": wdir_by, "wspd_by": wspd_by,
                "raw_wdir_by": [np.asarray(s["wdir"], float) for s in series],
                "raw_wspd_by": [np.asarray(s["wspd"], float) for s in series],
                "names": names}
    # variable skalar
    with _LOCK:
        if multi:
            times, series = extract_points_multi(mylist, locs, var, start_int, end_int)
            dtimes, dser, dfield = read_domain_series_multi(mylist, var, start_int, end_int)
        else:
            times, series = extract_points(path, locs, var, start_date, days)
            dtimes, dser, dfield = read_domain_series(path, var, start_date, days)
    raw_sbl = _series_by_loc(series, var)
    sbl = []; outlier_counts = []
    for values in raw_sbl:
        cleaned, rejected = filter_weather_outliers(values, var)
        sbl.append(cleaned)
        outlier_counts.append(int(rejected.sum()))
    dser, domain_rejected = filter_weather_outliers(dser, var)
    cfg = POINT_CONFIG[var]
    res = GEO.analyze(times, sbl, names, cfg["label"], cfg["unit"],
                      domain={"mean_field": dfield, "domain_mean_series": dser,
                              "times": dtimes})
    res["meta"]["outliers_removed"] = int(sum(outlier_counts))
    res["meta"]["outliers_by_location"] = dict(zip(names, outlier_counts))
    res["meta"]["domain_outliers_removed"] = int(domain_rejected.sum())
    return {"circular": False, "result": res, "times": times,
            "series_by_loc": sbl, "raw_series_by_loc": raw_sbl,
            "names": names, "label": cfg["label"], "unit": cfg["unit"],
            "domain_series": dser.tolist()}


def geostat_fig(pack):
    if pack.get("circular"):
        return GEO.circular_figure(pack["result"], pack["times"], pack["wdir_by"],
                                   pack["wspd_by"], pack["names"])
    return GEO.make_figure(pack["result"], pack["times"], pack["series_by_loc"],
                           pack["names"], pack["label"], pack["unit"],
                           domain_series=pack["domain_series"])


def _geostat_month_key(value):
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m")
    text = str(value)
    return text[:7] if len(text) >= 7 else text


def geostat_monthly_analysis(pack, var):
    """Monthly-by-location distribution; precipitation also gets monthly totals."""
    raw_times = pack.get("times"); raw_names = pack.get("names")
    times = list(raw_times) if raw_times is not None else []
    names = list(raw_names) if raw_names is not None else []
    if pack.get("circular"):
        raw_series = pack.get("wdir_by")
        series_by_loc = list(raw_series) if raw_series is not None else []
        label = "10 m wind direction"
        unit = "degree (circular)"
    else:
        raw_series = pack.get("series_by_loc")
        series_by_loc = list(raw_series) if raw_series is not None else []
        label = pack.get("label") or str(var)
        unit = pack.get("unit") or ""
    if not times or not names or not series_by_loc:
        return {"png": None, "rows": [], "months": []}
    month_for_time = [_geostat_month_key(value) for value in times]
    months = sorted(set(month_for_time))
    grouped = {}; rows = []
    for location_index, location in enumerate(names):
        values = np.asarray(series_by_loc[location_index], dtype=float)
        usable = min(len(values), len(month_for_time))
        for month in months:
            data = values[:usable][np.asarray(month_for_time[:usable]) == month]
            data = data[np.isfinite(data)]
            grouped[(month, location)] = data
            rows.append({"month": month, "location": location, "n": int(data.size),
                         "mean": (float(np.mean(data)) if data.size else None),
                         "median": (float(np.median(data)) if data.size else None),
                         "std": (float(np.std(data, ddof=1)) if data.size > 1 else None),
                         "minimum": (float(np.min(data)) if data.size else None),
                         "maximum": (float(np.max(data)) if data.size else None),
                         "total": (float(np.sum(data)) if var == "tp" and data.size else None)})
    n_panels = 2 if var == "tp" else 1
    fig, axes = plt.subplots(n_panels, 1,
                             figsize=(max(11.5, len(months) * 1.7), 5.0 + 3.7 * (n_panels - 1)),
                             dpi=125, squeeze=False)
    axes = axes[:, 0]
    colors = plt.cm.Set2(np.linspace(0.05, 0.95, max(len(names), 2)))[:len(names)]
    cluster_width = 0.82; box_width = cluster_width / max(len(names), 1)
    for month_index, month in enumerate(months):
        for location_index, location in enumerate(names):
            data = grouped[(month, location)]
            if not data.size:
                continue
            position = month_index - cluster_width / 2 + box_width * (location_index + 0.5)
            box = axes[0].boxplot(data, positions=[position], widths=box_width * 0.82,
                                  patch_artist=True, showfliers=False,
                                  medianprops={"color": "#222", "linewidth": 1.25})
            box["boxes"][0].set_facecolor(colors[location_index]); box["boxes"][0].set_alpha(0.82)
    axes[0].set_xticks(range(len(months)), months)
    axes[0].set_ylabel(f"{label} ({unit})" if unit else label)
    axes[0].set_title("Monthly distribution by location — outliers removed", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.22); axes[0].set_axisbelow(True)
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=colors[i], label=location, alpha=0.82)
                      for i, location in enumerate(names)]
    axes[0].legend(handles=legend_handles, loc="best", fontsize=8, ncol=min(4, len(names)))
    if var == "wdir":
        axes[0].text(0.01, 0.02,
            "Wind direction is circular: values near 0° and 360° are adjacent.",
            transform=axes[0].transAxes, fontsize=8, color="#8a5a16")
    if var == "tp":
        x = np.arange(len(months)); width = 0.82 / max(len(names), 1)
        for location_index, location in enumerate(names):
            totals = [float(np.sum(grouped[(month, location)])) for month in months]
            offset = (location_index - (len(names) - 1) / 2.0) * width
            bars = axes[1].bar(x + offset, totals, width=width * 0.9,
                               color=colors[location_index], label=location)
            axes[1].bar_label(bars, labels=[f"{value:.1f}" for value in totals],
                              fontsize=7, padding=2, rotation=90)
        axes[1].set_xticks(x, months); axes[1].set_ylabel("Total precipitation (mm)")
        axes[1].set_title("Total precipitation for each month and location", fontweight="bold")
        axes[1].grid(axis="y", alpha=0.22); axes[1].set_axisbelow(True)
        axes[1].legend(fontsize=8, ncol=min(4, len(names)))
    fig.suptitle(f"Monthly geostatistical view: {label}", fontsize=14,
                 fontweight="bold", color="#0f3b54")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return {"png": _png(fig), "rows": rows, "months": months,
            "single_month": len(months) == 1, "precipitation_totals": var == "tp"}


def geostat_seasonal_comparison(season_packs, var):
    """Compare independently configured date ranges using filtered geostat data."""
    if not season_packs:
        return {"rows": [], "png": None, "circular": var == "wdir"}
    circular = bool(season_packs[0]["pack"].get("circular"))
    rows = []
    season_names = [item["name"] for item in season_packs]
    location_names = list(season_packs[0]["pack"].get("names") or [])
    colors = plt.cm.Set2(np.linspace(0.05, 0.95, max(len(location_names), 2)))

    if circular:
        fig = plt.figure(figsize=(13.5, 5.8), dpi=125)
        polar = fig.add_subplot(1, 2, 1, projection="polar")
        bars_ax = fig.add_subplot(1, 2, 2)
        for season_index, item in enumerate(season_packs):
            points = item["pack"]["result"].get("point", [])
            for location_index, point in enumerate(points):
                direction = point.get("circular_mean_from_deg")
                resultant = point.get("resultant_R")
                rows.append({
                    "season": item["name"], "start_date": item["start_date"],
                    "end_date": item["end_date"], "location": point.get("location"),
                    "n": point.get("n"), "circular_mean_deg": direction,
                    "resultant_R": resultant,
                    "circular_std_deg": point.get("circular_std_deg"),
                    "dominant_sector": point.get("dominant_sector"),
                    "dominant_frequency_pct": point.get("dominant_freq_pct"),
                    "mean_speed": point.get("mean_speed"),
                    "transport_alignment_index": point.get("transport_alignment_index"),
                    "pct_time_toward_target": point.get("pct_time_toward_target")})
                if direction is None or resultant is None:
                    continue
                theta = np.deg2rad(float(direction))
                color = colors[location_index % len(colors)]
                label = f"{item['name']} — {point.get('location', '')}"
                polar.plot([theta, theta], [0, float(resultant)], color=color,
                           alpha=0.55, linewidth=1.5)
                polar.scatter([theta], [float(resultant)], color=color, s=38,
                              marker=["o", "s", "^", "D", "P", "X"][season_index % 6],
                              label=label)
        polar.set_theta_zero_location("N"); polar.set_theta_direction(-1)
        polar.set_ylim(0, 1); polar.set_title("Seasonal mean direction and resultant R",
                                             fontweight="bold", pad=18)
        polar.grid(alpha=0.25)
        handles, labels = polar.get_legend_handles_labels()
        if handles:
            polar.legend(handles, labels, loc="upper left", bbox_to_anchor=(-0.30, -0.12),
                         fontsize=7, ncol=2)
        width = 0.82 / max(len(location_names), 1)
        x = np.arange(len(season_names))
        for location_index, location in enumerate(location_names):
            values = []
            for item in season_packs:
                point = next((p for p in item["pack"]["result"].get("point", [])
                              if p.get("location") == location), {})
                values.append(point.get("resultant_R", np.nan))
            offset = (location_index - (len(location_names) - 1) / 2.0) * width
            bars_ax.bar(x + offset, values, width=width * 0.9,
                        color=colors[location_index], label=location)
        bars_ax.set_xticks(x, season_names, rotation=20, ha="right")
        bars_ax.set_ylim(0, 1); bars_ax.set_ylabel("Resultant R")
        bars_ax.set_title("Directional consistency by season", fontweight="bold")
        bars_ax.grid(axis="y", alpha=0.22); bars_ax.legend(fontsize=8)
    else:
        n_panels = 2 if var == "tp" else 1
        fig, axes = plt.subplots(n_panels, 1, figsize=(max(12, len(season_names) * 2.0),
                                                       5.8 + 3.8 * (n_panels - 1)),
                                 dpi=125, squeeze=False)
        axes = axes[:, 0]
        cluster_width = 0.82
        box_width = cluster_width / max(len(location_names), 1)
        totals_by_location = {name: [] for name in location_names}
        for season_index, item in enumerate(season_packs):
            pack = item["pack"]; points = pack["result"].get("point", [])
            for location_index, location in enumerate(location_names):
                values = np.asarray(pack.get("series_by_loc", [])[location_index], float)
                values = values[np.isfinite(values)]
                point = next((p for p in points if p.get("location") == location), {})
                desc = point.get("descriptive", {})
                linreg = point.get("linreg", {})
                mk = point.get("mann_kendall", {})
                normal = point.get("normality_JB", {})
                total = float(np.sum(values)) if var == "tp" and values.size else None
                totals_by_location[location].append(total or 0.0)
                rows.append({
                    "season": item["name"], "start_date": item["start_date"],
                    "end_date": item["end_date"], "location": location,
                    "n": desc.get("n"), "mean": desc.get("mean"),
                    "median": desc.get("median"), "std": desc.get("std"),
                    "minimum": desc.get("min"), "maximum": desc.get("max"),
                    "total": total, "slope_per_day": linreg.get("slope_per_day"),
                    "regression_p_value": linreg.get("p_value"),
                    "mann_kendall_trend": mk.get("trend"),
                    "mann_kendall_p_value": mk.get("p_value"),
                    "normality_p_value": normal.get("p_value")})
                if values.size:
                    position = (season_index - cluster_width / 2 +
                                box_width * (location_index + 0.5))
                    box = axes[0].boxplot(
                        values, positions=[position], widths=box_width * 0.82,
                        patch_artist=True, showfliers=False,
                        medianprops={"color": "#222", "linewidth": 1.25})
                    box["boxes"][0].set_facecolor(colors[location_index])
                    box["boxes"][0].set_alpha(0.82)
        label = season_packs[0]["pack"].get("label") or str(var)
        unit = season_packs[0]["pack"].get("unit") or ""
        axes[0].set_xticks(range(len(season_names)), season_names, rotation=20, ha="right")
        axes[0].set_ylabel(f"{label} ({unit})" if unit else label)
        axes[0].set_title("Distribution comparison by configured season — outliers removed",
                          fontweight="bold")
        axes[0].grid(axis="y", alpha=0.22); axes[0].set_axisbelow(True)
        from matplotlib.patches import Patch
        axes[0].legend(
            handles=[Patch(facecolor=colors[i], alpha=0.82, label=location)
                     for i, location in enumerate(location_names)],
            fontsize=8, ncol=min(4, len(location_names)), loc="best")
        if var == "tp":
            x = np.arange(len(season_names)); width = 0.82 / max(len(location_names), 1)
            for location_index, location in enumerate(location_names):
                offset = (location_index - (len(location_names) - 1) / 2.0) * width
                bars = axes[1].bar(x + offset, totals_by_location[location],
                                   width=width * 0.9, color=colors[location_index],
                                   label=location)
                axes[1].bar_label(
                    bars, labels=[f"{value:.1f}" for value in totals_by_location[location]],
                    fontsize=7, padding=2, rotation=90)
            axes[1].set_xticks(x, season_names, rotation=20, ha="right")
            axes[1].set_ylabel("Total precipitation (mm)")
            axes[1].set_title("Total precipitation by configured season", fontweight="bold")
            axes[1].grid(axis="y", alpha=0.22); axes[1].legend(fontsize=8)
    fig.suptitle("Geostatistical comparison between configured seasons",
                 fontsize=14, fontweight="bold", color="#0f3b54")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return {"rows": rows, "png": _png(fig), "circular": circular,
            "season_names": season_names, "locations": location_names,
            "precipitation_totals": var == "tp"}


def compute_geostat_seasons(var, seasons, locs):
    """Run the normal geostatistical workflow independently for each date range."""
    if var not in GEOSTAT_VARS or not locs:
        return {"error": "Invalid variable or no Section-2 location/NPP selected."}
    if not isinstance(seasons, list) or not seasons:
        return {"error": "Add at least one season."}
    if len(seasons) > 12:
        return {"error": "A maximum of 12 seasons can be compared in one request."}
    results = []; successful = []
    for index, raw in enumerate(seasons, 1):
        row = raw if isinstance(raw, dict) else {}
        name = str(row.get("name") or f"Season {index}").strip()[:80]
        interpretation = str(row.get("interpretation") or "").strip()[:500]
        start_text = str(row.get("start_date") or row.get("start") or "")
        end_text = str(row.get("end_date") or row.get("end") or "")
        try:
            start_dt = datetime.datetime.strptime(start_text, "%Y-%m-%d").date()
            end_dt = datetime.datetime.strptime(end_text, "%Y-%m-%d").date()
        except ValueError:
            results.append({"no": index, "name": name, "start_date": start_text,
                            "end_date": end_text,
                            "error": "Dates must use YYYY-MM-DD."})
            continue
        if end_dt < start_dt:
            results.append({"no": index, "name": name, "start_date": start_text,
                            "end_date": end_text,
                            "error": "End date is earlier than start date."})
            continue
        days = (end_dt - start_dt).days + 1
        start_int = int(start_dt.strftime("%Y%m%d"))
        month = MONTHS[start_dt.month - 1]; year = start_dt.year
        key = geostat_key(month, year, var, start_int, days, locs)
        pack = bounded_cache_get(_GEO_CACHE, key)
        if pack is None:
            pack = compute_geostat(month, year, var, start_int, days, locs)
        if pack is None:
            results.append({"no": index, "name": name, "start_date": start_text,
                            "end_date": end_text, "days": days,
                            "error": ("Required ERA5 data are unavailable for this "
                                      "configured season.")})
            continue
        monthly = pack.get("monthly") or geostat_monthly_analysis(pack, var)
        pack["monthly"] = monthly
        bounded_cache_put(_GEO_CACHE, key, pack, 3)
        item = {"no": index, "name": name, "start_date": start_text,
                "end_date": end_text, "days": days,
                "interpretation": interpretation, "pack": pack}
        successful.append(item)
        results.append({
            "no": index, "name": name, "start_date": start_text,
            "end_date": end_text, "days": days, "interpretation": interpretation,
            "circular": bool(pack.get("circular")), "result": pack["result"],
            "fig": "data:image/png;base64," +
                   base64.b64encode(geostat_fig(pack)).decode(),
            "monthly": {
                "months": monthly.get("months", []),
                "single_month": monthly.get("single_month", False),
                "precipitation_totals": monthly.get("precipitation_totals", False),
                "rows": monthly.get("rows", []),
                "fig": ("data:image/png;base64," +
                        base64.b64encode(monthly["png"]).decode()
                        if monthly.get("png") else None)}})
    comparison = geostat_seasonal_comparison(successful, var)
    _GEO_SEASON_CACHE["last"] = {
        "variable": var, "label": POINT_CONFIG[var]["label"],
        "unit": POINT_CONFIG[var]["unit"], "locations": [dict(location) for location in locs],
        "items": successful, "comparison": comparison,
        "created": datetime.datetime.now().isoformat(timespec="seconds")}
    return {"ok": bool(successful), "variable": var,
            "label": POINT_CONFIG[var]["label"], "unit": POINT_CONFIG[var]["unit"],
            "requested": len(seasons), "completed": len(successful),
            "seasons": results,
            "comparison": {
                "rows": comparison.get("rows", []),
                "circular": comparison.get("circular", False),
                "season_names": comparison.get("season_names", []),
                "locations": comparison.get("locations", []),
                "precipitation_totals": comparison.get("precipitation_totals", False),
                "fig": ("data:image/png;base64," +
                        base64.b64encode(comparison["png"]).decode()
                        if comparison.get("png") else None)}}


def geostat_csv(pack):
    return GEO.circular_to_csv(pack["result"]) if pack.get("circular") \
        else GEO.result_to_csv(pack["result"])


def geostat_full_csv(pack, season_name=None, start_date=None, end_date=None):
    """One record per ERA5 timestamp and location, after the dashboard filter.

    The normal geostat CSV is deliberately a compact statistical summary.  This
    companion export retains the complete processed series so a thesis analysis
    can be reproduced without extracting the GRIB files again.
    """
    import csv
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    common = ["season", "season_start", "season_end"] if season_name is not None else []
    if pack.get("circular"):
        writer.writerow(common + ["timestamp_utc", "location", "raw_wind_direction_deg",
                                  "raw_wind_speed", "filtered_wind_direction_deg",
                                  "filtered_wind_speed", "retained_after_outlier_filter"])
        times = list(pack.get("times") or [])
        names = list(pack.get("names") or [])
        directions = list(pack.get("wdir_by") or [])
        speeds = list(pack.get("wspd_by") or [])
        raw_directions = list(pack.get("raw_wdir_by") or directions)
        raw_speeds = list(pack.get("raw_wspd_by") or speeds)
        for location_index, name in enumerate(names):
            dvals = np.asarray(directions[location_index], dtype=float)
            svals = np.asarray(speeds[location_index], dtype=float)
            raw_dvals = np.asarray(raw_directions[location_index], dtype=float)
            raw_svals = np.asarray(raw_speeds[location_index], dtype=float)
            for index, timestamp in enumerate(times):
                direction = dvals[index] if index < len(dvals) else np.nan
                speed = svals[index] if index < len(svals) else np.nan
                raw_direction = raw_dvals[index] if index < len(raw_dvals) else np.nan
                raw_speed = raw_svals[index] if index < len(raw_svals) else np.nan
                valid = bool(np.isfinite(direction) and np.isfinite(speed))
                prefix = [season_name, start_date, end_date] if common else []
                writer.writerow(prefix + [timestamp, name,
                                          raw_direction if np.isfinite(raw_direction) else "",
                                          raw_speed if np.isfinite(raw_speed) else "",
                                          direction if np.isfinite(direction) else "",
                                          speed if np.isfinite(speed) else "", int(valid)])
    else:
        writer.writerow(common + ["timestamp_utc", "location", "variable", "unit",
                                  "raw_value", "filtered_value",
                                  "retained_after_outlier_filter"])
        times = list(pack.get("times") or [])
        names = list(pack.get("names") or [])
        series = list(pack.get("series_by_loc") or [])
        raw_series = list(pack.get("raw_series_by_loc") or series)
        label = pack.get("label") or "weather_variable"
        unit = pack.get("unit") or ""
        for location_index, name in enumerate(names):
            values = np.asarray(series[location_index], dtype=float)
            raw_values = np.asarray(raw_series[location_index], dtype=float)
            for index, timestamp in enumerate(times):
                value = values[index] if index < len(values) else np.nan
                raw_value = raw_values[index] if index < len(raw_values) else np.nan
                valid = bool(np.isfinite(value))
                prefix = [season_name, start_date, end_date] if common else []
                writer.writerow(prefix + [timestamp, name, label, unit,
                                          raw_value if np.isfinite(raw_value) else "",
                                          value if valid else "", int(valid)])
    return output.getvalue()


def stability_pblh_export_csv(diagnostic, full=False):
    """Rectangular export for the paired Ri/PBLH diagnostic."""
    import csv
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    if not full:
        keys = ["location", "n", "ri_mean", "ri_std", "pblh_mean_m", "pblh_std_m",
                "stable_pct", "shallow_pct", "stable_shallow_pct",
                "pearson_r", "pearson_p", "spearman_rho", "spearman_p"]
        writer.writerow(keys)
        for row in diagnostic.get("rows", []):
            writer.writerow([row.get(key) for key in keys])
        return output.getvalue()
    writer.writerow(["timestamp_utc", "location", "bulk_richardson_number",
                     "pblh_m", "stable_ri_ge_0.25", "shallow_pblh_le_500m",
                     "stable_and_shallow"])
    times = list(diagnostic.get("times") or [])
    names = [row.get("location") for row in diagnostic.get("rows", [])]
    ri_rows = diagnostic.get("ri_by_location") or []
    blh_rows = diagnostic.get("pblh_by_location") or []
    for location_index, name in enumerate(names):
        ri = np.asarray(ri_rows[location_index], float)
        blh = np.asarray(blh_rows[location_index], float)
        for index, timestamp in enumerate(times):
            rv = ri[index] if index < len(ri) else np.nan
            bv = blh[index] if index < len(blh) else np.nan
            valid = np.isfinite(rv) and np.isfinite(bv)
            stable = bool(valid and rv >= .25); shallow = bool(valid and bv <= 500.0)
            writer.writerow([timestamp, name,
                             rv if np.isfinite(rv) else "", bv if np.isfinite(bv) else "",
                             int(stable) if valid else "", int(shallow) if valid else "",
                             int(stable and shallow) if valid else ""])
    return output.getvalue()


def _finite_summary(values):
    """Compact finite-value summary used by the preparedness matrix."""
    arr = np.asarray(values if values is not None else [], dtype=float)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return {"n": 0, "mean": None, "std": None, "median": None,
                "p10": None, "p90": None}
    return {"n": int(arr.size), "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90))}


def _preparedness_metric_pack(month, year, var, start_date, days, locs):
    key = geostat_key(month, year, var, start_date, days, locs)
    pack = bounded_cache_get(_GEO_CACHE, key)
    if pack is None:
        pack = compute_geostat(month, year, var, start_date, days, locs)
        if pack is not None:
            bounded_cache_put(_GEO_CACHE, key, pack, 12)
    return pack


def atmospheric_preparedness_overview(month, year, start_date, days, locs,
                                       receptor="Malaysia", thresholds=None):
    """Combine the meteorological evidence required for NPP dispersion readiness.

    This is an operational screening matrix, not an accident-probability or dose
    model.  The core variables follow the meteorological inputs required by an
    atmospheric-dispersion assessment: wind, stability, mixing height,
    precipitation and ambient temperature.  VC, IVT and friction velocity add
    mechanistic dilution, moisture-transport and turbulence evidence.
    """
    defaults = {"low_vc_m2s": 6000.0, "shallow_pblh_m": 500.0,
                "stable_ri": .25, "wet_mm": .1}
    limits = dict(defaults)
    for key, value in dict(thresholds or {}).items():
        try:
            value = float(value)
            if np.isfinite(value) and value >= 0:
                limits[key] = value
        except (TypeError, ValueError):
            pass
    required = [
        ("wdir", "core", "Transport direction, speed and persistence"),
        ("bulk_ri", "core", "Atmospheric stability"),
        ("blh", "core", "Mixing-layer depth"),
        ("tp", "core", "Wet-deposition potential"),
        ("t2m", "core", "Ambient-temperature context / plume rise"),
        ("ventilation_coefficient", "enhanced", "Combined dilution capacity"),
        ("ivt", "enhanced", "Column moisture transport"),
        ("zust", "enhanced", "Near-surface turbulent mixing"),
        ("msl", "context", "Synoptic pressure context"),
    ]
    packs = {}
    # Bulk-Ri already extracts paired PBLH; avoid a second 2-D pass when it is
    # available, but retain the standalone PBLH fallback for incomplete 3-D archives.
    for var, _category, _role in required:
        if var == "blh":
            continue
        packs[var] = _preparedness_metric_pack(
            month, year, var, start_date, days, locs)
    ri_diagnostic = ((packs.get("bulk_ri") or {}).get("stability_pblh") or {})
    if not ri_diagnostic.get("rows"):
        packs["blh"] = _preparedness_metric_pack(
            month, year, "blh", start_date, days, locs)

    availability = []
    for var, category, role in required:
        available = (bool(ri_diagnostic.get("rows")) if var == "blh"
                     else packs.get(var) is not None)
        if var == "blh" and not available:
            available = packs.get("blh") is not None
        availability.append({"variable": var, "label": POINT_CONFIG[var]["label"],
                             "category": category, "role": role,
                             "available": bool(available)})

    target = CAPITALS.get(receptor, MALAYSIA_TARGET)
    ri_rows = {row["location"]: row for row in ri_diagnostic.get("rows", [])}

    def values(var, index, key="series_by_loc"):
        pack = packs.get(var) or {}
        rows = pack.get(key) or []
        return np.asarray(rows[index], float) if index < len(rows) else np.asarray([], float)

    rows = []
    for index, loc in enumerate(locs):
        wind_pack = packs.get("wdir") or {}
        wind_direction = values("wdir", index, "wdir_by")
        wind_speed = values("wdir", index, "wspd_by")
        dt_hours = GEO._dt_hours(wind_pack.get("times") or [])
        bearing = GEO.bearing_deg(float(loc["lat"]), float(loc["lon"]),
                                  float(target[0]), float(target[1]))
        circular = GEO.circular_stats(wind_direction, wind_speed, dt_hours=dt_hours,
                                      target_bearing=bearing) or {}
        ri = values("bulk_ri", index)
        vc = values("ventilation_coefficient", index)
        ivt = values("ivt", index)
        precip = values("tp", index)
        friction = values("zust", index)
        temperature = values("t2m", index)
        mslp = values("msl", index)
        paired = ri_rows.get(loc["name"], {})
        if paired:
            paired_ri_rows = ri_diagnostic.get("ri_by_location") or []
            paired_blh_rows = ri_diagnostic.get("pblh_by_location") or []
            paired_ri = (np.asarray(paired_ri_rows[index], float)
                         if index < len(paired_ri_rows) else np.asarray([], float))
            paired_blh = (np.asarray(paired_blh_rows[index], float)
                          if index < len(paired_blh_rows) else np.asarray([], float))
            paired_valid = np.isfinite(paired_ri) & np.isfinite(paired_blh)
            pblh_summary = {"mean": paired.get("pblh_mean_m"),
                            "std": paired.get("pblh_std_m")}
            stable = paired_valid & (paired_ri >= limits["stable_ri"])
            shallow = paired_valid & (paired_blh <= limits["shallow_pblh_m"])
            stable_pct = (float(100 * np.mean(stable[paired_valid]))
                          if paired_valid.any() else None)
            shallow_pct = (float(100 * np.mean(shallow[paired_valid]))
                           if paired_valid.any() else None)
            stable_shallow_pct = (float(100 * np.mean((stable & shallow)[paired_valid]))
                                  if paired_valid.any() else None)
        else:
            pblh = values("blh", index)
            pblh_summary = _finite_summary(pblh)
            stable_pct = (float(100 * np.mean(ri[np.isfinite(ri)] >= limits["stable_ri"]))
                          if np.isfinite(ri).any() else None)
            shallow_pct = (float(100 * np.mean(pblh[np.isfinite(pblh)] <= limits["shallow_pblh_m"]))
                           if np.isfinite(pblh).any() else None)
            stable_shallow_pct = None
        wind_s = _finite_summary(wind_speed); ri_s = _finite_summary(ri)
        vc_s = _finite_summary(vc); ivt_s = _finite_summary(ivt)
        precip_s = _finite_summary(precip); friction_s = _finite_summary(friction)
        temperature_s = _finite_summary(temperature); mslp_s = _finite_summary(mslp)
        low_vc_pct = (float(100 * np.mean(vc[np.isfinite(vc)] < limits["low_vc_m2s"]))
                      if np.isfinite(vc).any() else None)
        wet_pct = (float(100 * np.mean(precip[np.isfinite(precip)] >= limits["wet_mm"]))
                   if np.isfinite(precip).any() else None)
        arrays = [wind_speed, ri, vc, ivt, precip, friction, temperature, mslp]
        completeness = [float(np.mean(np.isfinite(a))) for a in arrays if a.size]
        rows.append({
            "location": loc["name"], "latitude": float(loc["lat"]),
            "longitude": float(loc["lon"]), "receptor": receptor,
            "bearing_to_receptor_deg": bearing,
            "data_completeness_pct": (100 * float(np.mean(completeness))
                                      if completeness else 0.0),
            "wind_speed_mean_ms": wind_s["mean"], "wind_speed_std_ms": wind_s["std"],
            "transport_alignment_index": circular.get("transport_alignment_index"),
            "toward_receptor_pct": circular.get("pct_time_toward_target"),
            "max_direction_persistence_h": circular.get("persistence_max_hours"),
            "bulk_ri_mean": ri_s["mean"], "bulk_ri_std": ri_s["std"],
            "stable_pct": stable_pct,
            "pblh_mean_m": pblh_summary.get("mean"),
            "pblh_std_m": pblh_summary.get("std"), "shallow_pblh_pct": shallow_pct,
            "stable_and_shallow_pct": stable_shallow_pct,
            "vc_mean_m2s": vc_s["mean"], "vc_std_m2s": vc_s["std"],
            "vc_p10_m2s": vc_s["p10"], "low_vc_pct": low_vc_pct,
            "ivt_mean_kg_m1_s1": ivt_s["mean"], "ivt_std_kg_m1_s1": ivt_s["std"],
            "ivt_p90_kg_m1_s1": ivt_s["p90"],
            "precip_total_mm": (float(np.nansum(precip)) if np.isfinite(precip).any() else None),
            "wet_period_pct": wet_pct,
            "friction_velocity_mean_ms": friction_s["mean"],
            "friction_velocity_std_ms": friction_s["std"],
            "temperature_mean_c": temperature_s["mean"],
            "temperature_std_c": temperature_s["std"],
            "mslp_mean_hpa": mslp_s["mean"], "mslp_std_hpa": mslp_s["std"],
        })
    png = atmospheric_preparedness_figure(rows, limits, receptor)
    result = {"rows": rows, "availability": availability, "thresholds": limits,
              "receptor": receptor, "target_latlon": list(target),
              "period": [str(start_date), int(days)], "png": png,
              "interpretation": ("Relative screening evidence only; it does not replace "
                                 "HYSPLIT concentration/deposition/dose calculations or "
                                 "constitute an accident probability.")}
    _GEO_PREP_CACHE["last"] = result
    return result


def atmospheric_preparedness_figure(rows, thresholds, receptor):
    """Academic multi-panel comparison of preparedness-relevant mechanisms."""
    names = [row["location"] for row in rows]
    n = len(names); x = np.arange(n)
    colours = plt.cm.Set2(np.linspace(0, 1, max(n, 1)))
    fig = plt.figure(figsize=(15, 12), facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.08, 1, 1], hspace=.36, wspace=.25)

    metrics = [
        ("toward_receptor_pct", "Toward receptor", "%"),
        ("max_direction_persistence_h", "Direction persistence", "h"),
        ("stable_and_shallow_pct", "Stable + shallow", "%"),
        ("low_vc_pct", "Low ventilation", "%"),
        ("wet_period_pct", "Wet periods", "%"),
        ("ivt_p90_kg_m1_s1", "IVT P90", "kg m⁻¹ s⁻¹"),
    ]
    raw = np.asarray([[row.get(key) if row.get(key) is not None else np.nan
                       for key, _label, _unit in metrics] for row in rows], float)
    scaled = np.full_like(raw, np.nan)
    for col, (key, _label, _unit) in enumerate(metrics):
        if key in {"toward_receptor_pct", "stable_and_shallow_pct", "low_vc_pct",
                   "wet_period_pct"}:
            scaled[:, col] = raw[:, col] / 100.0
        elif key == "max_direction_persistence_h":
            scaled[:, col] = np.clip(raw[:, col] / 72.0, 0, 1)
        else:
            vmax = np.nanmax(raw[:, col]) if np.isfinite(raw[:, col]).any() else np.nan
            scaled[:, col] = raw[:, col] / vmax if np.isfinite(vmax) and vmax > 0 else np.nan
    ax0 = fig.add_subplot(gs[0, :])
    image = ax0.imshow(scaled, aspect="auto", vmin=0, vmax=1, cmap="YlOrRd")
    ax0.set_xticks(range(len(metrics)), [label for _key, label, _unit in metrics],
                   rotation=18, ha="right")
    ax0.set_yticks(range(n), names)
    for i in range(n):
        for j, (_key, _label, unit) in enumerate(metrics):
            value = raw[i, j]
            text = "NA" if not np.isfinite(value) else f"{value:.1f}{unit if unit in {'%', 'h'} else ''}"
            ax0.text(j, i, text, ha="center", va="center", fontsize=8,
                     color="white" if np.isfinite(scaled[i, j]) and scaled[i, j] > .62 else "#172b38")
    fig.colorbar(image, ax=ax0, shrink=.72, pad=.015,
                 label="Indicator scale (0–1; IVT is relative across selected locations)")
    ax0.set_title("A. Atmospheric preparedness indicator matrix (not accident probability)",
                  loc="left", fontweight="bold")

    ax1 = fig.add_subplot(gs[1, 0])
    vc_mean = np.asarray([row.get("vc_mean_m2s") for row in rows], float)
    vc_std = np.asarray([row.get("vc_std_m2s") for row in rows], float)
    ax1.bar(x, vc_mean, yerr=vc_std, capsize=4, color=colours, alpha=.82)
    ax1.axhline(thresholds["low_vc_m2s"], color="#b43746", ls="--", lw=1.5,
                label=f"Low-VC screening threshold ({thresholds['low_vc_m2s']:g})")
    ax1.set_xticks(x, names, rotation=22, ha="right")
    ax1.set_ylabel("VC mean ± SD (m² s⁻¹)"); ax1.set_title(
        "B. Atmospheric dilution capacity", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=.22); ax1.legend(frameon=False, fontsize=8)

    ax2 = fig.add_subplot(gs[1, 1])
    width = .25
    for shift, key, label, colour in [(-width, "stable_pct", "Stable Ri", "#3b6fa1"),
                                      (0, "shallow_pblh_pct", "Shallow PBLH", "#d9a441"),
                                      (width, "stable_and_shallow_pct", "Joint occurrence", "#a94654")]:
        ax2.bar(x + shift, [row.get(key) or 0 for row in rows], width=width,
                label=label, color=colour, alpha=.86)
    ax2.set_xticks(x, names, rotation=22, ha="right"); ax2.set_ylim(0, 100)
    ax2.set_ylabel("Occurrence (%)"); ax2.set_title(
        "C. Stability and mixing-layer confinement", loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=.22); ax2.legend(frameon=False, fontsize=8)

    ax3 = fig.add_subplot(gs[2, 0])
    width = .25
    for shift, key, label, colour in [(-width, "toward_receptor_pct", f"Toward {receptor}", "#287c8e"),
                                      (0, "low_vc_pct", "Low VC", "#b44a58"),
                                      (width, "wet_period_pct", "Wet period", "#4778b5")]:
        ax3.bar(x + shift, [row.get(key) or 0 for row in rows], width=width,
                label=label, color=colour, alpha=.86)
    ax3.set_xticks(x, names, rotation=22, ha="right"); ax3.set_ylim(0, 100)
    ax3.set_ylabel("Time fraction (%)"); ax3.set_title(
        "D. Transport, confinement and washout opportunity", loc="left", fontweight="bold")
    ax3.grid(axis="y", alpha=.22); ax3.legend(frameon=False, fontsize=8)

    ax4 = fig.add_subplot(gs[2, 1])
    ivt = np.asarray([row.get("ivt_p90_kg_m1_s1") for row in rows], float)
    rain = np.asarray([row.get("precip_total_mm") for row in rows], float)
    bars = ax4.bar(x, ivt, color="#4778b5", alpha=.78, label="IVT P90")
    ax4.set_ylabel("IVT P90 (kg m⁻¹ s⁻¹)", color="#345f91")
    ax4.tick_params(axis="y", labelcolor="#345f91"); ax4.grid(axis="y", alpha=.18)
    ax4b = ax4.twinx(); ax4b.plot(x, rain, color="#ad6a22", marker="o", lw=1.8,
                                  label="Total precipitation")
    ax4b.set_ylabel("Total precipitation (mm)", color="#8a541b")
    ax4b.tick_params(axis="y", labelcolor="#8a541b")
    ax4.set_xticks(x, names, rotation=22, ha="right")
    ax4.set_title("E. Moisture transport and precipitation", loc="left",
                  fontweight="bold")
    ax4.legend([bars, ax4b.lines[0]], ["IVT P90", "Total precipitation"],
               frameon=False, fontsize=8, loc="upper left")

    fig.suptitle(f"NPP Atmospheric-Dispersion Preparedness Overview | Receptor: {receptor}",
                 fontsize=15, fontweight="bold", color="#10394d", y=.99)
    fig.text(.5, .008,
             "Thresholds are configurable screening references. Confirm consequences with the "
             "dispersion, deposition and dose modules.", ha="center", fontsize=8.5,
             color="#53636c")
    fig.subplots_adjust(left=.08, right=.94, bottom=.08, top=.94)
    return _png(fig)


def write_dict_rows_csv(path, rows):
    """Write heterogeneous result dictionaries without silently dropping fields."""
    import csv
    rows = list(rows or [])
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        if not fields:
            handle.write("no_data\n")
            return
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def geostat_key(month, year, var, start, days, locs):
    return json.dumps([month, year, var, start, days,
                       [(l["name"], l["lat"], l["lon"], l.get("elev", 10.0))
                        for l in locs]])


def run_trajectory(month, year, dd, hh, locs, run_hours, receptor=None, source='ERA5'):
    if not os.path.exists(HYSPLIT_CONTROL):
        return {"error": "CONTROL template not found: hysplit4/working/CONTROL"}
    tpl = TRAJ.read_control_template(traj_template_path())
    mm = MONTHS.index(month) + 1
    coords = [(l["lat"], l["lon"], l.get("elev", 10.0)) for l in locs]
    # blok met DINAMIK ikut sumber terpilih: hanya fail yang meliputi tempoh
    import datetime as _dt
    sdt = _dt.datetime(year, mm, dd, hh)
    edt = sdt + _dt.timedelta(hours=run_hours)
    lo, hi = (sdt, edt) if sdt <= edt else (edt, sdt)
    mf = met_files_for(source, lo, hi)
    ctrl, met_files = TRAJ.build_control(year, mm, dd, hh, coords, run_hours, tpl, met_files=mf)
    need_met = [fn for (_, fn) in met_files]
    with open(HYSPLIT_CONTROL, "w", encoding="utf-8") as f:
        f.write(ctrl)
    try:
        if os.path.exists(SETUP_CFG):
            os.remove(SETUP_CFG)   # keep trajectory runs free of the dispersion SETUP.CFG
    except Exception:
        pass
    ok, log = TRAJ.run_hysplit(HYSPLIT_WORKING, HYSPLIT_EXE)
    if not ok:
        return {"error": "HYSPLIT could not run (this executable is Windows-only; "
                "run the app on your Windows machine).", "log": log[-1600:],
                "control": ctrl}
    tdump = os.path.join(HYSPLIT_WORKING, "tdump")
    if not os.path.exists(tdump):
        return {"error": "tdump file was not produced.", "log": log[-1600:], "control": ctrl}
    parsed = TRAJ.parse_tdump(tdump)
    rows = TRAJ.clean_tdump(parsed)
    if not rows:
        return {"error": "HYSPLIT finished but produced no trajectory points (empty tdump). "
                "The required ARL met files are likely missing. Files needed for this "
                "period: " + ", ".join(need_met) + ". Ensure those files exist "
                "(ERAyymm format) in the met folder, or check WARNING & MESSAGE in "
                "hysplit4/working.",
                "required_met": need_met, "log": log[-1600:], "control": ctrl}
    labels = {i + 1: locs[i]["name"] for i in range(len(locs))}
    by = {}
    for r in rows:
        by.setdefault(r["trajectory"], []).append(r)
    align = TRAJ.trajectory_alignment(by, labels)
    ensemble = TRAJ.ensemble_consistency(by, labels)
    reach = None; receptor_box = None
    if receptor and receptor in COUNTRY_BBOX:
        receptor_box = (receptor, COUNTRY_BBOX[receptor])
        reach = receptor_reach(by, COUNTRY_BBOX[receptor])
    _TRAJ_CACHE["last"] = {"rows": rows, "labels": labels,
                           "start": (month, year, mm, dd, hh),
                           "align": align, "ensemble": ensemble,
                           "receptor_box": receptor_box,
                           "tag": f"{month}{year}_{dd:02d}_{hh:02d}h_{run_hours}h"}
    # register EACH Section-2 location as a risk source (one trajectory each)
    try:
        _rtag = f"S4_{month}{year}_{dd:02d}_{hh:02d}h"
        for _i, _l in enumerate(locs):
            _tid = _i + 1
            _seq = by.get(_tid)
            if not _seq:
                continue
            register_risk_source(float(_l["lat"]), float(_l["lon"]),
                                 {_tid: _seq}, {_tid: sdt}, _rtag)
    except Exception as _e:
        print("register_risk_source (Section 4) failed:", _e)
    top = TRAJ.plot_topview(rows, base_dir=BASE_DIR, labels=labels, receptor=receptor_box)
    side = TRAJ.plot_sideview(rows, labels=labels)
    return {"ok": True, "n_traj": parsed["ntraj"], "direction": parsed["direction"],
            "n_rows": len(rows), "rows": rows[:3000], "alignment": align,
            "ensemble": ensemble, "reach": reach, "receptor": receptor,
            "met_files": need_met,
            "top": "data:image/png;base64," + base64.b64encode(top).decode(),
            "side": "data:image/png;base64," + base64.b64encode(side).decode(),
            "control": ctrl}


ENSEMBLE_MET_SOURCES = ("ERA5", "GDAS", "NCEP")


def _trajectory_groups(rows):
    grouped = {}
    for row in rows or []:
        grouped.setdefault(int(row["trajectory"]), []).append(row)
    return grouped


def _trajectory_pair_metrics(rows_a, rows_b):
    """Compare matching source trajectories at their common HYSPLIT ages."""
    ga, gb = _trajectory_groups(rows_a), _trajectory_groups(rows_b)
    distances = []; endpoints = []; directions = []; extents = []; parallelism = []
    for tid in sorted(set(ga).intersection(gb)):
        sa, sb = ga[tid], gb[tid]
        ma = {round(float(r.get("age_h", 0)), 3): r for r in sa}
        mb = {round(float(r.get("age_h", 0)), 3): r for r in sb}
        common = sorted(set(ma).intersection(mb))
        for age in common:
            a, b = ma[age], mb[age]
            distances.append(RD.haversine_km(a["latitude"], a["longitude"],
                                             b["latitude"], b["longitude"]))
        # Compare the direction of every matching path segment. Dot product = -1
        # for opposite and +1 for parallel; map it to the requested 0..1 scale.
        for age0, age1 in zip(common[:-1], common[1:]):
            a0, a1 = ma[age0], ma[age1]
            b0, b1 = mb[age0], mb[age1]
            mean_lat = math.radians((a0["latitude"] + a1["latitude"] +
                                     b0["latitude"] + b1["latitude"]) / 4.0)
            va = np.asarray([(a1["longitude"] - a0["longitude"]) * math.cos(mean_lat),
                             a1["latitude"] - a0["latitude"]], float)
            vb = np.asarray([(b1["longitude"] - b0["longitude"]) * math.cos(mean_lat),
                             b1["latitude"] - b0["latitude"]], float)
            den = float(np.linalg.norm(va) * np.linalg.norm(vb))
            if den > 1e-12:
                cosine = float(np.clip(np.dot(va, vb) / den, -1.0, 1.0))
                parallelism.append((cosine + 1.0) / 2.0)
        ea = max(sa, key=lambda r: abs(float(r.get("age_h", 0))))
        eb = max(sb, key=lambda r: abs(float(r.get("age_h", 0))))
        za = min(sa, key=lambda r: abs(float(r.get("age_h", 0))))
        zb = min(sb, key=lambda r: abs(float(r.get("age_h", 0))))
        endpoints.append(RD.haversine_km(ea["latitude"], ea["longitude"],
                                         eb["latitude"], eb["longitude"]))
        ba = RD.bearing_deg(za["latitude"], za["longitude"],
                            ea["latitude"], ea["longitude"])
        bb = RD.bearing_deg(zb["latitude"], zb["longitude"],
                            eb["latitude"], eb["longitude"])
        directions.append(abs((ba - bb + 180.0) % 360.0 - 180.0))
        extents.extend([RD.haversine_km(za["latitude"], za["longitude"],
                                        ea["latitude"], ea["longitude"]),
                        RD.haversine_km(zb["latitude"], zb["longitude"],
                                        eb["latitude"], eb["longitude"])])
    if not distances:
        return None
    return {"n_points": len(distances),
            "mean_path_separation_km": float(np.mean(distances)),
            "max_path_separation_km": float(np.max(distances)),
            "endpoint_separation_km": float(np.mean(endpoints)) if endpoints else None,
            "direction_difference_deg": float(np.mean(directions)) if directions else None,
            "parallelism_index": float(np.mean(parallelism)) if parallelism else None,
            "n_direction_segments": len(parallelism),
            "mean_transport_distance_km": float(np.mean(extents)) if extents else None}


def _plot_met_trajectory_ensemble(success, locs, receptor=None):
    colors = {"ERA5": "#15667f", "GDAS": "#d07b32", "NCEP": "#7d4e8c"}
    fig, ax = plt.subplots(figsize=(9.2, 7.0), dpi=120)
    try:
        TRAJ._draw_landsea(ax, BASE_DIR)
    except Exception:
        pass
    for source, result in success.items():
        first = True
        for tid, seq in _trajectory_groups(result.get("rows")).items():
            seq = sorted(seq, key=lambda r: float(r.get("age_h", 0)))
            ax.plot([r["longitude"] for r in seq], [r["latitude"] for r in seq],
                    color=colors.get(source, "#555"), lw=1.8, alpha=.82,
                    label=source if first else None)
            first = False
    for loc in locs:
        ax.plot(loc["lon"], loc["lat"], "*", ms=13, color="#e0a94e", mec="#173646")
    if receptor in COUNTRY_BBOX:
        la0, la1, lo0, lo1 = COUNTRY_BBOX[receptor]
        ax.fill([lo0, lo1, lo1, lo0], [la0, la0, la1, la1],
                color="#b23b3b", alpha=.08, edgecolor="#b23b3b", linestyle="--")
    ax.set_title("HYSPLIT meteorological ensemble — ERA5 / GDAS / NCEP")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(True, alpha=.24)
    ax.legend(title="Meteorological input")
    ax.set_aspect("equal", adjustable="datalim"); fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()


def _three_way_trajectory_metrics(rows):
    """Aggregate the three pairwise comparisons into one all-dataset row."""
    if not rows:
        return None
    def mean_of(key):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else None
    maxima = [float(row["max_path_separation_km"]) for row in rows
              if row.get("max_path_separation_km") is not None]
    return {"comparison": "ERA5 + GDAS + NCEP", "comparison_type": "three_way",
            "parallelism_index": mean_of("parallelism_index"),
            "n_direction_segments": sum(int(row.get("n_direction_segments", 0)) for row in rows),
            "n_points": sum(int(row.get("n_points", 0)) for row in rows),
            "mean_path_separation_km": mean_of("mean_path_separation_km"),
            "max_path_separation_km": max(maxima) if maxima else None,
            "endpoint_separation_km": mean_of("endpoint_separation_km"),
            "direction_difference_deg": mean_of("direction_difference_deg"),
            "mean_transport_distance_km": mean_of("mean_transport_distance_km")}


def run_trajectory_ensemble(month, year, dd, hh, locs, run_hours, receptor=None):
    outputs = []; success = {}
    had_previous = "last" in _TRAJ_CACHE
    previous = _TRAJ_CACHE.get("last")
    for source in ENSEMBLE_MET_SOURCES:
        with _LOCK:
            result = run_trajectory(month, year, dd, hh, locs, run_hours,
                                    receptor=receptor, source=source)
            full_rows = list(_TRAJ_CACHE.get("last", {}).get("rows", result.get("rows", [])))
        if result.get("ok"):
            # run_trajectory limits JSON rows; retain the full in-memory path for comparison.
            result["rows"] = full_rows
            success[source] = result
            outputs.append({"source": source, "ok": True,
                            "n_traj": result.get("n_traj"),
                            "n_rows": result.get("n_rows"),
                            "met_files": result.get("met_files", []),
                            "top": result.get("top"), "side": result.get("side")})
        else:
            outputs.append({"source": source, "ok": False,
                            "error": result.get("error", "trajectory failed"),
                            "log": result.get("log", "")[-1000:]})
    if had_previous:
        _TRAJ_CACHE["last"] = previous
    else:
        _TRAJ_CACHE.pop("last", None)
    pairwise = []
    names = list(success)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            metric = _trajectory_pair_metrics(success[names[i]]["rows"],
                                               success[names[j]]["rows"])
            if metric:
                metric.update({"source_a": names[i], "source_b": names[j]})
                pairwise.append(metric)
    # A separate table per NPP/source trajectory. It contains the three pairwise
    # rows plus one row evaluating ERA5, GDAS and NCEP together.
    by_npp = []
    grouped = {source: _trajectory_groups(result["rows"])
               for source, result in success.items()}
    for tid, loc in enumerate(locs, 1):
        npp_rows = []
        available = [source for source in ENSEMBLE_MET_SOURCES
                     if source in grouped and grouped[source].get(tid)]
        for i in range(len(available)):
            for j in range(i + 1, len(available)):
                source_a, source_b = available[i], available[j]
                metric = _trajectory_pair_metrics(grouped[source_a][tid],
                                                   grouped[source_b][tid])
                if metric:
                    metric.update({"source_a": source_a, "source_b": source_b,
                                   "comparison": source_a + " / " + source_b,
                                   "comparison_type": "pairwise"})
                    npp_rows.append(metric)
        if len(available) == 3:
            combined = _three_way_trajectory_metrics(npp_rows)
            if combined:
                npp_rows.append(combined)
        by_npp.append({"trajectory_id": tid, "npp": loc.get("name", f"NPP {tid}"),
                       "lat": loc.get("lat"), "lon": loc.get("lon"),
                       "available_sources": available, "rows": npp_rows})
    consistency = None
    if pairwise:
        mean_sep = float(np.mean([x["mean_path_separation_km"] for x in pairwise]))
        mean_dir = float(np.mean([x["direction_difference_deg"] for x in pairwise]))
        mean_extent = float(np.mean([x["mean_transport_distance_km"] for x in pairwise]))
        parallel_values = [x["parallelism_index"] for x in pairwise
                           if x.get("parallelism_index") is not None]
        mean_parallel = float(np.mean(parallel_values)) if parallel_values else None
        spatial_score = math.exp(-mean_sep / max(mean_extent, 50.0))
        direction_score = mean_parallel if mean_parallel is not None else \
                          max(0.0, 1.0 - mean_dir / 90.0)
        consistency = {"score_pct": round(100.0 * (.75 * spatial_score + .25 * direction_score), 1),
                       "parallelism_index": round(mean_parallel, 4)
                           if mean_parallel is not None else None,
                       "mean_path_separation_km": round(mean_sep, 1),
                       "mean_direction_difference_deg": round(mean_dir, 1),
                       "mean_transport_distance_km": round(mean_extent, 1),
                       "formula": "75% spatial agreement + 25% parallelism; parallelism 0=opposite, 1=parallel"}
    overlay = _plot_met_trajectory_ensemble(success, locs, receptor) if success else b""
    response = {"ok": bool(success), "n_success": len(success), "n_requested": 3,
                "sources": outputs, "pairwise": pairwise, "by_npp": by_npp,
                "consistency": consistency,
                "overlay": ("data:image/png;base64," + base64.b64encode(overlay).decode())
                           if overlay else None}
    _ENSEMBLE_CACHE["trajectory"] = response
    return response


def _dispersion_footprint(last, threshold_frac=1e-3):
    """Peak-over-time normalised plume footprint for consistency comparison."""
    peak_by_cell = {}
    for frame in last.get("frames", []):
        lats, lons, data = frame.get("lat", []), frame.get("lon", []), frame.get("data", {})
        for i, (lat, lon) in enumerate(zip(lats, lons)):
            total = 0.0
            for field in last.get("fields", []):
                values = data.get(field)
                if values is not None and i < len(values):
                    total += max(float(values[i]), 0.0)
            key = (round(float(lat), 4), round(float(lon), 4))
            peak_by_cell[key] = max(peak_by_cell.get(key, 0.0), total)
    peak = max(peak_by_cell.values(), default=0.0)
    active = {key for key, value in peak_by_cell.items()
              if peak > 0 and value >= peak * float(threshold_frac)}
    if active:
        weights = np.asarray([peak_by_cell[key] for key in active], float)
        lats = np.asarray([key[0] for key in active], float)
        lons = np.asarray([key[1] for key in active], float)
        centroid = (float(np.average(lats, weights=weights)),
                    float(np.average(lons, weights=weights)))
    else:
        centroid = None
    return {"cells": active, "centroid": centroid, "peak": peak}


def _dispersion_confidence_area(footprints, grid_res, src, tgt,
                                source_name, target_name):
    """Nested spatial agreement areas across successful meteorological runs."""
    n_sources = len(footprints)
    if n_sources < 1:
        return None
    cell_counts = {}
    for footprint in footprints.values():
        for cell in footprint.get("cells", set()):
            cell_counts[cell] = cell_counts.get(cell, 0) + 1
    if not cell_counts:
        return {"ok": False, "error": "All successful footprints were empty.",
                "n_sources": n_sources}

    def area_of(cells):
        cells = list(cells)
        if not cells:
            return 0.0
        info = RD.plume_coverage_area_km2(
            [x[0] for x in cells], [x[1] for x in cells], [1.0] * len(cells),
            dlat=float(grid_res), dlon=float(grid_res), threshold_frac=0.0)
        return float(info.get("area_km2", 0.0))

    union_area = area_of(cell_counts)
    majority_count = n_sources // 2 + 1
    tiers = []
    exact_areas = {}
    for count in range(1, n_sources + 1):
        at_least = [cell for cell, support in cell_counts.items() if support >= count]
        exact = [cell for cell, support in cell_counts.items() if support == count]
        area = area_of(at_least); exact_area = area_of(exact); exact_areas[count] = exact_area
        if count == 1:
            label = "Possible envelope"
        elif count == n_sources:
            label = "Unanimous core"
        elif count == majority_count:
            label = "Majority-confidence area"
        else:
            label = f"At least {count}-dataset support"
        tiers.append({"minimum_datasets": count, "of_datasets": n_sources,
                      "agreement_fraction": count / float(n_sources), "label": label,
                      "cells": len(at_least), "area_km2": round(area, 1),
                      "percent_of_union": round(100.0 * area / union_area, 2)
                          if union_area > 0 else None,
                      "exact_support_area_km2": round(exact_area, 1)})
    weighted = (sum(exact_areas[count] * count / float(n_sources)
                    for count in exact_areas) / union_area) if union_area > 0 else None
    majority = next((x for x in tiers if x["minimum_datasets"] == majority_count), None)
    unanimous = tiers[-1]
    png = RD.plot_ensemble_confidence_map(
        cell_counts, n_sources, src, tgt, source_name, target_name)
    expected = set(ENSEMBLE_MET_SOURCES)
    return {"ok": True, "n_sources": n_sources,
            "sources": list(footprints),
            "complete_three_source": set(footprints) == expected,
            "threshold_pct_of_each_peak": 0.1,
            "tiers": tiers,
            "union_area_km2": round(union_area, 1),
            "majority_minimum_datasets": majority_count,
            "majority_area_km2": majority.get("area_km2") if majority else None,
            "majority_percent_of_union": majority.get("percent_of_union") if majority else None,
            "unanimous_area_km2": unanimous.get("area_km2"),
            "unanimous_percent_of_union": unanimous.get("percent_of_union"),
            "area_weighted_agreement_pct": round(100.0 * weighted, 2)
                if weighted is not None else None,
            "interpretation": ("Empirical spatial agreement of normalised >=0.1%-of-peak "
                               "footprints; it is not a calibrated probability or 95% CI."),
            "fig": ("data:image/png;base64," + base64.b64encode(png).decode()
                    if png else None)}


def _malaysia_peak_point(last):
    """Largest threshold-qualified AIR activity at an exact Malaysian polygon."""
    districts = load_districts()
    if not districts:
        return None
    best = None; positive_samples = 0; unique_points = set()
    for frame_index, frame in enumerate(last.get("frames", [])):
        lats = np.asarray(frame.get("lat", []), float)
        lons = np.asarray(frame.get("lon", []), float)
        if not len(lats):
            continue
        district_index = DIST.assign_points(lats, lons, districts)
        inside = district_index >= 0
        if not inside.any():
            continue
        air_fields = [field for field in last.get("fields", [])
                      if not str(field).endswith("00000")]
        for field in (air_fields or last.get("fields", [])):
            values = np.asarray(frame.get("data", {}).get(field, []), float)
            if len(values) != len(lats):
                continue
            minimum = float(dispersion_reach_setting()["activity_min"])
            valid = inside & np.isfinite(values) & (values >= minimum if minimum > 0 else values > 0)
            positive_samples += int(valid.sum())
            for idx in np.where(valid)[0]:
                unique_points.add((round(float(lats[idx]), 4), round(float(lons[idx]), 4)))
            if not valid.any():
                continue
            candidates = np.where(valid)[0]
            idx = int(candidates[np.argmax(values[candidates])])
            value = float(values[idx])
            if best is None or value > best["value"]:
                di = int(district_index[idx]); district = districts[di]
                best = {"value": value, "lat": round(float(lats[idx]), 4),
                        "lon": round(float(lons[idx]), 4), "field": field,
                        "district": district.get("name", ""),
                        "state": district.get("state", ""),
                        "frame_index": frame_index,
                        "time": pretty_time_label(frame.get("label", str(frame_index)))}
    if best is not None:
        best["positive_samples"] = positive_samples
        best["unique_points"] = len(unique_points)
    return best


def _malaysia_deposition_peak(last):
    """Largest ground-deposition value from the same CDUMP inside Malaysia.

    This deliberately follows the Multi-Dispersion convention: fields whose
    HYSPLIT level suffix is 00000 are deposition (Bq/m2), and the reported
    value is the largest individual deposition field over all output frames.
    """
    districts = load_districts()
    if not districts:
        return None
    deposition_fields = [field for field in last.get("fields", [])
                         if str(field).endswith("00000")]
    if not deposition_fields:
        return None
    best = None; positive_samples = 0; unique_points = set()
    for frame_index, frame in enumerate(last.get("frames", [])):
        lats = np.asarray(frame.get("lat", []), float)
        lons = np.asarray(frame.get("lon", []), float)
        if not len(lats):
            continue
        district_index = DIST.assign_points(lats, lons, districts)
        inside = district_index >= 0
        if not inside.any():
            continue
        for field in deposition_fields:
            values = np.asarray(frame.get("data", {}).get(field, []), float)
            if len(values) != len(lats):
                continue
            valid = inside & np.isfinite(values) & (values > 0)
            positive_samples += int(valid.sum())
            for idx in np.where(valid)[0]:
                unique_points.add((round(float(lats[idx]), 4),
                                   round(float(lons[idx]), 4)))
            if not valid.any():
                continue
            candidates = np.where(valid)[0]
            idx = int(candidates[np.argmax(values[candidates])])
            value = float(values[idx])
            if best is None or value > best["value"]:
                di = int(district_index[idx]); district = districts[di]
                best = {"value": value, "lat": round(float(lats[idx]), 4),
                        "lon": round(float(lons[idx]), 4), "field": str(field),
                        "district": district.get("name", ""),
                        "state": district.get("state", ""),
                        "frame_index": frame_index,
                        "time": pretty_time_label(frame.get("label", str(frame_index)))}
    if best is not None:
        best["positive_samples"] = positive_samples
        best["unique_points"] = len(unique_points)
    return best


def _malaysia_dose_peak_from_dg(dg_result):
    """Select the exact Malaysian maximum from a Multi-style DG integration."""
    if not dg_result or not dg_result.get("ok"):
        return None
    grid = list(dg_result.get("cumulative_grid") or [])
    districts = load_districts()
    if not grid or not districts:
        return None
    lats = np.asarray([point[0] for point in grid], float)
    lons = np.asarray([point[1] for point in grid], float)
    values = np.asarray([point[2] for point in grid], float)
    district_index = DIST.assign_points(lats, lons, districts)
    valid = (district_index >= 0) & np.isfinite(values) & (values > 0)
    if not valid.any():
        return None
    candidates = np.where(valid)[0]
    idx = int(candidates[np.argmax(values[candidates])])
    district = districts[int(district_index[idx])]
    end_utc = dg_result.get("end_utc")
    time_label = (end_utc.strftime("%Y-%m-%d %H:%M UTC")
                  if isinstance(end_utc, datetime.datetime) else "Final DG output")
    return {"value_mSv": float(values[idx]),
            "lat": round(float(lats[idx]), 4),
            "lon": round(float(lons[idx]), 4),
            "district": district.get("name", ""),
            "state": district.get("state", ""),
            "time": time_label, "positive_points": int(valid.sum()),
            "n_frames": dg_result.get("n_frames", 0),
            "method": dg_result.get("method")}


def _malaysia_arrival_point(last, start_dt):
    """Earliest threshold-qualified AIR arrival inside an exact Malaysian district."""
    districts = load_districts()
    if not districts:
        return None
    reach_setting = dispersion_reach_setting()
    activity_min = float(reach_setting["activity_min"])
    air_fields = [field for field in last.get("fields", [])
                  if not str(field).endswith("00000")]
    if not air_fields:
        return None
    scenario_peak = 0.0
    for frame in last.get("frames", []):
        for field in air_fields:
            values = np.asarray(frame.get("data", {}).get(field, []), float)
            if values.size and np.isfinite(values).any():
                scenario_peak = max(scenario_peak, float(np.nanmax(values)))
    qualifying_minimum = (activity_min if activity_min > 0 else
                          scenario_peak * float(_DISPERSION_REACH["legacy_fraction"]))
    if scenario_peak <= 0:
        return None
    for frame_index, frame in enumerate(last.get("frames", [])):
        lats = np.asarray(frame.get("lat", []), float)
        lons = np.asarray(frame.get("lon", []), float)
        if not len(lats):
            continue
        district_index = DIST.assign_points(lats, lons, districts)
        inside = district_index >= 0
        if not inside.any():
            continue
        maximum_air = np.zeros(len(lats), dtype=float)
        best_field = np.full(len(lats), "", dtype=object)
        for field in air_fields:
            values = np.asarray(frame.get("data", {}).get(field, []), float)
            if len(values) != len(lats):
                continue
            better = np.isfinite(values) & (values > maximum_air)
            maximum_air[better] = values[better]
            best_field[better] = str(field)
        valid = inside & np.isfinite(maximum_air) & (maximum_air >= qualifying_minimum)
        if not valid.any():
            continue
        candidates = np.where(valid)[0]
        idx = int(candidates[np.argmax(maximum_air[candidates])])
        di = int(district_index[idx]); district = districts[di]
        frame_time = _dose_frame_utc(frame.get("label"))
        arrival_h = ((frame_time - start_dt).total_seconds() / 3600.0
                     if frame_time is not None else None)
        if arrival_h is None or arrival_h < 0:
            arrival_h = float(frame_index + 1)
        return {"arrival_h": float(arrival_h), "value": float(maximum_air[idx]),
                "lat": round(float(lats[idx]), 4), "lon": round(float(lons[idx]), 4),
                "field": str(best_field[idx]), "district": district.get("name", ""),
                "state": district.get("state", ""), "frame_index": frame_index,
                "time": pretty_time_label(frame.get("label", str(frame_index))),
                "qualified_points_in_frame": int(valid.sum()),
                "qualifying_activity_min": float(qualifying_minimum),
                "criterion": reach_setting["mode"]}
    return None


def _annotate_ensemble_malaysia_points(outputs, key, value_key, prefer_minimum=False):
    """Add per-metric ERA5 separation and relative value to source result points."""
    items = [item for item in outputs if item.get("ok") and item.get(key)]
    era5_item = next((item for item in items if item.get("source") == "ERA5"), None)
    era5_point = era5_item.get(key) if era5_item else None
    values = [float(item[key][value_key]) for item in items
              if item[key].get(value_key) is not None]
    reference_value = (min(values) if prefer_minimum else max(values)) if values else None
    distances = []
    for item in items:
        point = item[key]
        if era5_point is None:
            point["separation_from_era5_km"] = None
        elif item.get("source") == "ERA5":
            point["separation_from_era5_km"] = 0.0
        else:
            distance = RD.haversine_km(
                float(era5_point["lat"]), float(era5_point["lon"]),
                float(point["lat"]), float(point["lon"]))
            point["separation_from_era5_km"] = round(float(distance), 1)
            distances.append(float(distance))
        value = point.get(value_key)
        if value is None or reference_value is None:
            point["relative_to_ensemble_reference"] = None
        elif prefer_minimum:
            point["relative_to_ensemble_reference"] = float(value) - reference_value
        else:
            point["relative_to_ensemble_reference"] = (
                float(value) / reference_value if reference_value > 0 else None)
    return {"era5": ({"lat": era5_point["lat"], "lon": era5_point["lon"],
                      "district": era5_point.get("district"),
                      "state": era5_point.get("state")} if era5_point else None),
            "reference_value": reference_value,
            "mean_separation_from_era5_km": (float(np.mean(distances))
                                               if distances else None)}



def _footprint_from_grid(LON, LAT, C, threshold_frac=1e-3):
    vals = np.asarray(C, float)
    cmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else 0.0
    if cmax <= 0:
        return {"cells": set(), "centroid": None, "max": 0.0}
    mask = np.isfinite(vals) & (vals >= cmax * float(threshold_frac))
    cells = set()
    lats = []; lons = []
    for j, i in np.argwhere(mask):
        la = float(LAT[j, i]); lo = float(LON[j, i])
        cells.add((round(la, 3), round(lo, 3)))
        lats.append(la); lons.append(lo)
    centroid = (float(np.mean(lats)), float(np.mean(lons))) if lats else None
    dx = float(np.nanmedian(np.abs(np.diff(LON[0, :])))) if LON.shape[1] > 1 else 0.1
    dy = float(np.nanmedian(np.abs(np.diff(LAT[:, 0])))) if LAT.shape[0] > 1 else dx
    return {"cells": cells, "centroid": centroid, "max": cmax,
            "grid_res": float(np.mean([x for x in (dx, dy) if x > 0]) or 0.1)}


def _trajectory_env_from_met_source(lat, lon, name, start_ymd, hour, run_hours, source):
    """Estimate mean transport wind from a one-start HYSPLIT trajectory using the
    selected ARL meteorological source. This keeps Gaussian/Eulerian ensemble
    members tied to GDAS/NCEP when direct point-weather extraction is unavailable.
    """
    import datetime as dt
    try:
        sdt = dt.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    except ValueError:
        return None, "Start date must be YYYYMMDD."
    old_last = _TRAJ_CACHE.get("last")
    old_had = "last" in _TRAJ_CACHE
    try:
        res = run_trajectory(MONTHS[sdt.month - 1], sdt.year, sdt.day, sdt.hour,
                             [{"name": name, "lat": lat, "lon": lon, "elev": 20.0}],
                             int(run_hours), None, source)
    finally:
        if old_had:
            _TRAJ_CACHE["last"] = old_last
        else:
            _TRAJ_CACHE.pop("last", None)
    if not res.get("ok"):
        return None, res.get("error", "Trajectory wind estimate failed.")
    seq = sorted([r for r in res.get("rows", []) if int(r.get("trajectory", 1)) == 1],
                 key=lambda r: float(r.get("age_h", 0.0)))
    if len(seq) < 2:
        return None, "Trajectory wind estimate produced fewer than two points."
    us = []; vs = []; dirs = []
    for a, b in zip(seq[:-1], seq[1:]):
        dt_h = abs(float(b.get("age_h", 0.0)) - float(a.get("age_h", 0.0)))
        if dt_h <= 0:
            continue
        la0, lo0 = float(a["lat"]), float(a["lon"])
        la1, lo1 = float(b["lat"]), float(b["lon"])
        km_per_lon = 111.32 * math.cos(math.radians((la0 + la1) * 0.5))
        dx_km = (lo1 - lo0) * km_per_lon
        dy_km = (la1 - la0) * 110.57
        u = dx_km * 1000.0 / (dt_h * 3600.0)
        v = dy_km * 1000.0 / (dt_h * 3600.0)
        if math.isfinite(u) and math.isfinite(v):
            us.append(u); vs.append(v)
            dirs.append((math.degrees(math.atan2(u, v)) + 360.0) % 360.0)
    if not us:
        return None, "Trajectory wind estimate has no valid movement segments."
    um, vm = float(np.mean(us)), float(np.mean(vs))
    speed = math.hypot(um, vm)
    if speed < 0.05:
        return None, "Trajectory wind estimate is nearly calm."
    to_dir = (math.degrees(math.atan2(um, vm)) + 360.0) % 360.0
    from_dir = (to_dir + 180.0) % 360.0
    rr = np.radians(dirs)
    R = np.hypot(float(np.mean(np.cos(rr))), float(np.mean(np.sin(rr))))
    dir_std = float(np.degrees(np.sqrt(max(-2.0 * np.log(max(R, 1e-6)), 0.0))))
    return {"mean_u": um, "mean_v": vm, "speed": speed,
            "mean_wind_speed": speed, "from_dir": from_dir, "to_dir": to_dir,
            "dir_std": min(max(dir_std, 6.0), 60.0), "mean_blh": 1000.0,
            "series": [], "met_note": "Mean wind estimated from same-source HYSPLIT trajectory."}, None


def _ensemble_source_env(lat, lon, name, start_ymd, hour, run_hours, source):
    import datetime as dt
    if source == "ERA5":
        days = max(1, int(math.ceil(float(run_hours) / 24.0)))
        mylist, si, ei = months_in_range(start_ymd, days)
        with _LOCK:
            env = sample_source_env(mylist, si, ei, lat, lon)
        if env:
            env = dict(env)
            env["met_note"] = "ERA5 source-point weather sampled directly."
            return env, None
    return _trajectory_env_from_met_source(lat, lon, name, start_ymd, hour, run_hours, source)


def _run_gaussian_member(lat, lon, name, country, start_ymd, run_hours, env,
                         half_life_h=192.0, span_deg=None):
    tgt = CAPITALS.get(country, MALAYSIA_TARGET)
    dist = RD.haversine_km(lat, lon, tgt[0], tgt[1])
    if span_deg is None:
        span_deg = max(20.0, min(60.0, dist / 90.0 + 12.0))
    LON, LAT, C = RD.gaussian_plume_grid(
        lat, lon, env["mean_u"], env["mean_v"], Q=1e12,
        half_life_h=float(half_life_h), span_deg=float(span_deg),
        spread_deg=float(env.get("dir_std") or 20.0),
        H_mix=float(env.get("mean_blh") or 1000.0),
        max_hours=max(6.0, float(run_hours)))
    cmax = float(np.nanmax(C)) if np.isfinite(C).any() else 0.0
    ct = grid_receptor_activity(LON, LAT, C, country, tgt)
    reaches, ratio, reach_setting = dispersion_reach_decision(ct, cmax)
    coverage = RD.plume_coverage_area_km2(LAT, LON, C, threshold_frac=1e-3)
    png = RD.plot_dispersion(LON, LAT, C, (lat, lon), tgt, name, country,
                             conc_at_target=ct, reaches=reaches,
                             u_ms=env["mean_u"], v_ms=env["mean_v"])
    return {"ok": True, "engine": "gaussian", "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
            "reaches": bool(reaches), "receptor_ratio": round(ratio, 5),
            "receptor_activity": ct, "reach_activity_setting": reach_setting,
            "coverage_area_km2": round(coverage["area_km2"], 1),
            "coverage_cells": coverage["n_cells"], "coverage_threshold_pct": 0.1,
            "mean_speed": round(float(env.get("speed") or math.hypot(env["mean_u"], env["mean_v"])), 2),
            "spread_deg": round(float(env.get("dir_std") or 20.0), 1),
            "footprint": _footprint_from_grid(LON, LAT, C)}


def _run_other_approach_ensemble(lat, lon, name, country, start_ymd, hour, run_hours,
                                 grid_res=.10, grid_span=60.0,
                                 include_gaussian=True, include_eulerian=True,
                                 half_life_h=192.0, K=5000.0, v_dep=0.005):
    approaches = {}
    for engine, enabled in (("gaussian", include_gaussian), ("eulerian", include_eulerian)):
        if enabled:
            approaches[engine] = {"engine": engine, "sources": [], "footprints": {}}
    if not approaches:
        return None
    tgt = CAPITALS.get(country, MALAYSIA_TARGET)
    for source in ENSEMBLE_MET_SOURCES:
        env, err = _ensemble_source_env(lat, lon, name, start_ymd, hour, run_hours, source)
        for engine, pack in approaches.items():
            if err or not env:
                pack["sources"].append({"source": source, "ok": False,
                                        "error": err or "No meteorological environment."})
                continue
            try:
                if engine == "gaussian":
                    res = _run_gaussian_member(lat, lon, name, country, start_ymd,
                                               run_hours, env, half_life_h, grid_span)
                else:
                    res = run_eulerian(lat, lon, name, country, start_ymd, hour,
                                       max(1, int(math.ceil(float(run_hours) / 24.0))), source,
                                       half_life_h=float(half_life_h), K=float(K),
                                       v_dep=float(v_dep), span_deg=float(grid_span),
                                       source_env=env, allow_spatial_era5=(source == "ERA5"))
                    if res.get("ok"):
                        res["receptor_ratio"] = round((res.get("reach_pct") or 0.0) / 100.0, 5)
                        # Rebuild the Eulerian footprint cheaply from the rendered metadata is not
                        # possible, so run the same numerical core without plotting for overlap.
                        LON, LAT, C, _Ug, _Vg, _meta = RD.eulerian_advdiff_grid(
                            lat, lon, env["mean_u"], env["mean_v"],
                            run_hours=max(6, int(math.ceil(float(run_hours)))),
                            span_deg=float(grid_span), K=float(K),
                            half_life_h=float(half_life_h), H_mix=float(env.get("mean_blh") or 1000.0),
                            v_dep=float(v_dep), Q=1e12)
                        res["footprint"] = _footprint_from_grid(LON, LAT, C)
                if res.get("ok"):
                    fp = res.pop("footprint", None)
                    if fp is not None:
                        pack["footprints"][source] = fp
                    pack["sources"].append({"source": source, "ok": True,
                                            "reaches": res.get("reaches"),
                                            "receptor_ratio": res.get("receptor_ratio"),
                                            "coverage_area_km2": res.get("coverage_area_km2"),
                                            "coverage_cells": res.get("coverage_cells"),
                                            "mean_speed": res.get("mean_speed") or res.get("speed"),
                                            "met_note": env.get("met_note"),
                                            "fig": res.get("fig")})
                else:
                    pack["sources"].append({"source": source, "ok": False,
                                            "error": res.get("error", f"{engine} failed")})
            except Exception as exc:
                pack["sources"].append({"source": source, "ok": False,
                                        "error": str(exc)[:500]})
    for engine, pack in approaches.items():
        fps = pack.pop("footprints", {})
        pack["n_success"] = sum(1 for x in pack["sources"] if x.get("ok"))
        try:
            fp_res = [float(v.get("grid_res", grid_res)) for v in fps.values() if v.get("grid_res")]
            confidence_grid_res = float(np.mean(fp_res)) if fp_res else grid_res
            pack["confidence_area"] = _dispersion_confidence_area(
                fps, confidence_grid_res, (lat, lon), tgt, name, country) if fps else {"ok": False, "error": "No footprints."}
        except Exception as exc:
            pack["confidence_area"] = {"ok": False, "error": f"Confidence-area calculation failed: {exc}"}
    return approaches

def run_dispersion_ensemble(lat, lon, name, country, start_ymd, hour,
                            run_hours, height=20.0, grid_res=.10,
                            grid_span=60.0, out_every=3, nuclides=None,
                            numpar=2500, maxpar=500000,
                            other_approaches=False, half_life_h=192.0,
                            K=5000.0, v_dep=0.005):
    tgt = CAPITALS.get(country, MALAYSIA_TARGET)
    outputs = []; footprints = {}
    start_dt = datetime.datetime.strptime(str(start_ymd), "%Y%m%d").replace(hour=int(hour))
    numpar = max(1, int(numpar))
    maxpar = max(numpar, int(maxpar))
    # Match Multi-Dispersion: one source-term CONTROL/CDUMP per meteorological
    # dataset, then derive air activity, deposition and DG dose from that CDUMP.
    try:
        activity_unit_text = write_activity_unit(nuclides or [])
    except Exception:
        activity_unit_text = None
    had_previous = "last" in _DISP_CACHE
    previous = _DISP_CACHE.get("last")
    for source in ENSEMBLE_MET_SOURCES:
        result = run_hysplit_dispersion(
            lat, lon, name, country, tgt, start_ymd, hour, run_hours, source,
            height=height, grid_res=grid_res, grid_span=grid_span,
            out_every=out_every, nuclides=nuclides,
            numpar=numpar, maxpar=maxpar, render=True)
        if result.get("ok"):
            last_run = _DISP_CACHE.get("last", {})
            footprint = _dispersion_footprint(last_run)
            malaysia_peak = _malaysia_peak_point(last_run)
            malaysia_deposition_peak = _malaysia_deposition_peak(last_run)
            malaysia_arrival = _malaysia_arrival_point(last_run, start_dt)
            malaysia_dose_peak = None; dose_error = None
            if activity_unit_text:
                try:
                    dg_result = dg_cumulative_district_max(
                        load_districts(), out_every, "DG_ENSEMBLE",
                        bbox=COUNTRY_BBOX.get("Malaysia"), include_grid=True)
                    if dg_result.get("ok"):
                        malaysia_dose_peak = _malaysia_dose_peak_from_dg(dg_result)
                        if malaysia_dose_peak is None:
                            dose_error = "No positive cumulative effective dose inside Malaysia."
                    else:
                        dose_error = dg_result.get("error", "DG dose conversion failed.")
                except Exception as exc:
                    dose_error = str(exc)
            else:
                dose_error = ("No supported dose-conversion radionuclide is present "
                              "in the Section 07B source-term table.")
            footprints[source] = footprint
            outputs.append({"source": source, "ok": True,
                            "n_frames": result.get("n_frames"),
                            "fields": result.get("fields", []),
                            "reaches": result.get("reaches"),
                            "receptor_ratio": result.get("receptor_ratio"),
                            "coverage_area_km2": result.get("coverage_area_km2"),
                            "coverage_cells": result.get("coverage_cells"),
                            "malaysia_peak": malaysia_peak,
                            "malaysia_deposition_peak": malaysia_deposition_peak,
                            "malaysia_arrival": malaysia_arrival,
                            "malaysia_dose_peak": malaysia_dose_peak,
                            "dose_error": dose_error,
                            "fig": result.get("full_fig") or result.get("fig")})
        else:
            outputs.append({"source": source, "ok": False,
                            "error": result.get("error", "dispersion failed"),
                            "log": result.get("log", "")[-1000:]})
    if had_previous:
        _DISP_CACHE["last"] = previous
    else:
        _DISP_CACHE.pop("last", None)
    pairwise = []
    names = list(footprints)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = footprints[names[i]], footprints[names[j]]
            union = a["cells"] | b["cells"]
            overlap = a["cells"] & b["cells"]
            jaccard = len(overlap) / len(union) if union else 0.0
            centroid_km = None
            if a["centroid"] and b["centroid"]:
                centroid_km = RD.haversine_km(a["centroid"][0], a["centroid"][1],
                                              b["centroid"][0], b["centroid"][1])
            pairwise.append({"source_a": names[i], "source_b": names[j],
                             "jaccard": round(jaccard, 4),
                             "overlap_cells": len(overlap), "union_cells": len(union),
                             "centroid_separation_km": round(centroid_km, 1)
                             if centroid_km is not None else None})
    consistency = None
    if pairwise:
        mean_j = float(np.mean([x["jaccard"] for x in pairwise]))
        centroid_values = [x["centroid_separation_km"] for x in pairwise
                           if x["centroid_separation_km"] is not None]
        areas = [float(x["coverage_area_km2"]) for x in outputs
                 if x.get("ok") and x.get("coverage_area_km2") is not None]
        area_cv = (100.0 * float(np.std(areas)) / float(np.mean(areas))) \
                  if areas and np.mean(areas) > 0 else None
        sets = [footprints[x]["cells"] for x in names]
        common = set.intersection(*sets) if sets else set()
        union = set.union(*sets) if sets else set()
        reach_values = [x.get("reaches") for x in outputs if x.get("ok")]
        consistency = {"score_pct": round(mean_j * 100.0, 1),
                       "mean_pairwise_jaccard": round(mean_j, 4),
                       "all_source_intersection_over_union":
                           round(len(common) / len(union), 4) if union else 0.0,
                       "mean_centroid_separation_km":
                           round(float(np.mean(centroid_values)), 1) if centroid_values else None,
                       "coverage_area_cv_pct": round(area_cv, 1) if area_cv is not None else None,
                       "receptor_reach_agreement": len(set(reach_values)) <= 1,
                       "formula": "mean pairwise Jaccard overlap of >=0.1%-of-peak footprints"}
    dose_reference = _annotate_ensemble_malaysia_points(
        outputs, "malaysia_dose_peak", "value_mSv")
    arrival_reference = _annotate_ensemble_malaysia_points(
        outputs, "malaysia_arrival", "arrival_h", prefer_minimum=True)
    activity_reference = _annotate_ensemble_malaysia_points(
        outputs, "malaysia_peak", "value")
    deposition_reference = _annotate_ensemble_malaysia_points(
        outputs, "malaysia_deposition_peak", "value")
    malaysia_peaks = [x["malaysia_peak"] for x in outputs
                      if x.get("ok") and x.get("malaysia_peak")]
    malaysia_peak_pairwise = []
    peak_items = [x for x in outputs if x.get("ok") and x.get("malaysia_peak")]
    for i in range(len(peak_items)):
        for j in range(i + 1, len(peak_items)):
            a, b = peak_items[i], peak_items[j]
            pa, pb = a["malaysia_peak"], b["malaysia_peak"]
            distance = RD.haversine_km(pa["lat"], pa["lon"], pb["lat"], pb["lon"])
            malaysia_peak_pairwise.append({"source_a": a["source"], "source_b": b["source"],
                                            "separation_km": round(distance, 1)})
    # ERA5 is the fixed reference requested by the dashboard: its separation is
    # exactly zero; GDAS and NCEP are measured from ERA5's Malaysia maximum point.
    era5_item = next((item for item in peak_items if item["source"] == "ERA5"), None)
    era5_peak = era5_item.get("malaysia_peak") if era5_item else None
    era5_reference_distances = []
    for item in peak_items:
        peak = item["malaysia_peak"]
        if not era5_peak:
            peak["separation_from_era5_km"] = None
        elif item["source"] == "ERA5":
            peak["separation_from_era5_km"] = 0.0
        else:
            distance = RD.haversine_km(era5_peak["lat"], era5_peak["lon"],
                                       peak["lat"], peak["lon"])
            peak["separation_from_era5_km"] = round(distance, 1)
            era5_reference_distances.append(distance)
    comparable_field = (malaysia_peaks[0]["field"] if malaysia_peaks and
                        len({x["field"] for x in malaysia_peaks}) == 1 else None)
    malaysia_values = [x["value"] for x in malaysia_peaks
                       if x["field"] == comparable_field]
    malaysia_reference = max(malaysia_values, default=0.0)
    for item in outputs:
        peak = item.get("malaysia_peak")
        if peak:
            peak["relative_to_ensemble_max"] = round(
                peak["value"] / malaysia_reference, 4) \
                if malaysia_reference > 0 and peak["field"] == comparable_field else None
    try:
        confidence_area = _dispersion_confidence_area(
            footprints, grid_res, (lat, lon), tgt, name, country)
    except Exception as exc:
        confidence_area = {"ok": False,
                           "error": f"Confidence-area calculation failed: {exc}",
                           "n_sources": len(footprints)}
    other = None
    if other_approaches:
        other = _run_other_approach_ensemble(
            lat, lon, name, country, start_ymd, hour, run_hours,
            grid_res=grid_res, grid_span=grid_span,
            include_gaussian=True, include_eulerian=True,
            half_life_h=half_life_h, K=K, v_dep=v_dep)
    response = {"ok": bool(footprints), "n_success": len(footprints), "n_requested": 3,
                "sources": outputs, "pairwise": pairwise, "consistency": consistency,
                "confidence_area": confidence_area, "other_approaches": other,
                "malaysia_peak_reference": malaysia_reference or None,
                "malaysia_comparable_field": comparable_field,
                "malaysia_peak_pairwise": malaysia_peak_pairwise,
                "malaysia_metric_references": {
                    "max_cumulative_dose": dose_reference,
                    "minimum_arrival": arrival_reference,
                    "max_activity_concentration": activity_reference,
                    "max_ground_deposition": deposition_reference},
                "hysplit_control_runs": sum(1 for item in outputs if item.get("ok")),
                "particle_settings": {"numpar": numpar, "maxpar": maxpar},
                "processing_flow": ("one source-term CONTROL/CDUMP per met dataset; "
                                    "air activity, ground deposition and DG cumulative "
                                    "dose are derived from the same CDUMP"),
                "malaysia_peak_era5_reference":
                    {"lat": era5_peak["lat"], "lon": era5_peak["lon"],
                     "district": era5_peak["district"], "state": era5_peak["state"]}
                    if era5_peak else None,
                "malaysia_peak_mean_separation_from_era5_km":
                    round(float(np.mean(era5_reference_distances)), 1)
                    if era5_reference_distances else None,
                "threshold_pct": .1}
    _ENSEMBLE_CACHE["dispersion"] = response
    return response


def _snap_dt(start_dt, age_h):
    import datetime as dt
    adt = start_dt + dt.timedelta(hours=float(age_h))
    snap = int(round((adt.hour + adt.minute / 60.0) / 3.0)) * 3
    base = dt.datetime(adt.year, adt.month, adt.day) + dt.timedelta(hours=snap)
    return int(base.strftime("%Y%m%d")), base.hour * 100


def extract_traj_weather(var):
    """Extract variable cuaca pada setiap koordinat sepanjang trajektori terakhir,
    pada masa parcel di titik itu. Sedar-elevasi: variable 3D diambil pada aras
    pressure yang sepadan dengan ELEVASI titik trajektori; variable permukaan
    (zust, tp, blh, msl, sp) diambil dari data 2D."""
    import datetime as dt
    last = _TRAJ_CACHE.get("last")
    if not last or "start" not in last:
        return {"error": "Generate a trajectory first (Section 4)."}
    month, year, mm, dd, hh = last["start"]
    cfg = POINT_CONFIG[var]
    by = {}
    for r in last["rows"]:
        by.setdefault(r["trajectory"], []).append(r)
    start_dt = dt.datetime(year, mm, dd, hh)

    use3d = (var in VAR_3D) and (find_3d(month, year) is not None)
    if use3d:
        info = VAR_3D[var]; need = set(info["sn3d"]); path = find_3d(month, year)
        want = {}     # (level, date, time) -> [(tid, idx, lat, lon)]
        for tid, seq in by.items():
            for idx, r in enumerate(seq):
                di, ti = _snap_dt(start_dt, r["age_h"])
                lv = nearest_level(r.get("elevation_m", 10.0))
                want.setdefault((lv, di, ti), []).append((tid, idx, r["latitude"], r["longitude"]))
        store = {tid: {sn: [np.nan] * len(seq) for sn in need} for tid, seq in by.items()}
        max_dt = max(k[1] for k in want) if want else 0
        with _LOCK:
            with open(path, "rb") as f:
                while True:
                    gid = ec.codes_grib_new_from_file(f)
                    if gid is None:
                        break
                    d = ec.codes_get(gid, "validityDate")
                    if d > max_dt:
                        ec.codes_release(gid); break     # lepas julat masa trajektori
                    sn = ec.codes_get(gid, "shortName")
                    if sn in need:
                        t = ec.codes_get(gid, "validityTime")
                        lv = ec.codes_get(gid, "level")
                        pts = want.get((lv, d, t))
                        if pts:
                            for (tid, idx, lat, lon) in pts:
                                nr = ec.codes_grib_find_nearest(gid, lat, lon)[0]
                                store[tid][sn][idx] = nr["value"]
                    ec.codes_release(gid)
        rbt = {}
        for tid, seq in by.items():
            if info["kind"] == "wind":
                u = np.array(store[tid]["u"]); v = np.array(store[tid]["v"])
                wx = np.sqrt(u**2 + v**2) if var == "wspd" else (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
            else:
                wx = info["conv"](np.array(store[tid][info["sn3d"][0]]))
            newseq = []
            for idx, r in enumerate(seq):
                nr = dict(r); nr["wx"] = float(wx[idx]) if np.isfinite(wx[idx]) else None
                newseq.append(nr)
            rbt[tid] = newseq
        source = "3D (pressure level from each point elevation)"
    else:
        path = find_2d(month, year)
        if not path:
            return {"error": f"No weather file {month}{year}2Dgrib.grib for the trajectory time."}
        is_wind = cfg["kind"] == "windrose"
        need = ["10u", "10v"] if is_wind else [cfg["sn"]]
        want = {}
        for tid, seq in by.items():
            for idx, r in enumerate(seq):
                di, ti = _snap_dt(start_dt, r["age_h"])
                want.setdefault((di, ti), []).append((tid, idx, r["latitude"], r["longitude"]))
        store = {tid: {sn: [np.nan] * len(seq) for sn in need} for tid, seq in by.items()}
        max_dt = max(k[0] for k in want) if want else 0
        with _LOCK:
            with open(path, "rb") as f:
                while True:
                    gid = ec.codes_grib_new_from_file(f)
                    if gid is None:
                        break
                    d = ec.codes_get(gid, "validityDate")
                    if d > max_dt:
                        ec.codes_release(gid); break
                    t = ec.codes_get(gid, "validityTime")
                    sn = ec.codes_get(gid, "shortName")
                    if sn in need and (d, t) in want:
                        for (tid, idx, lat, lon) in want[(d, t)]:
                            nr = ec.codes_grib_find_nearest(gid, lat, lon)[0]
                            store[tid][sn][idx] = nr["value"]
                    ec.codes_release(gid)
        rbt = {}
        for tid, seq in by.items():
            if is_wind:
                u = np.array(store[tid]["10u"]); v = np.array(store[tid]["10v"])
                wx = np.sqrt(u**2 + v**2) if var == "wspd" else (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
            else:
                wx = np.array(store[tid][cfg["sn"]]) * cfg["scale"] + cfg["offset"]
            newseq = []
            for idx, r in enumerate(seq):
                nr = dict(r); nr["wx"] = float(wx[idx]) if np.isfinite(wx[idx]) else None
                newseq.append(nr)
            rbt[tid] = newseq
        source = "2D (surface)"

    outlier_counts = {}
    if var != "wdir":
        clean_var = "wspd" if var == "wspd" else var
        for tid, seq in rbt.items():
            vals = [r.get("wx", np.nan) for r in seq]
            cleaned, rejected = filter_weather_outliers(vals, clean_var)
            for row, value in zip(seq, cleaned):
                row["wx"] = float(value) if np.isfinite(value) else None
            outlier_counts[str(tid)] = int(rejected.sum())
    _TRAJ_CACHE["weather"] = {"rbt": rbt, "var": var, "label": cfg["label"],
                             "unit": cfg["unit"], "labels": last["labels"],
                             "circular": (var == "wdir"), "tag": last["tag"],
                             "outliers_removed": outlier_counts}
    png = TRAJ.plot_traj_weather(rbt, cfg["label"], cfg["unit"], labels=last["labels"],
                                 base_dir=BASE_DIR, circular=(var == "wdir"))
    return {"ok": True, "var": var, "label": cfg["label"], "unit": cfg["unit"],
            "source": source, "outliers_removed": int(sum(outlier_counts.values())),
            "fig": "data:image/png;base64," + base64.b64encode(png).decode()}


def traj_stability_along_path(sel=None):
    """Bulk Richardson number + environmental lapse rate at EACH point along the last
    trajectory (one pass over the 3-D GRIB, sampling a vertical profile per point at the
    time the parcel was there). Classifies every point stable/unstable. If Ri>=0.25 or the
    lapse rate is sub-adiabatic (<5.5 K/km) the point is flagged STABIL."""
    import datetime as dt
    last = _TRAJ_CACHE.get("last")
    if not last or "start" not in last:
        return {"error": "Generate a trajectory first (Section 4)."}
    month, year, mm, dd, hh = last["start"]
    path3d = find_3d(month, year)
    if not path3d:
        return {"error": f"No 3-D file {month}{year}3Dgrib.grib — bulk Richardson & lapse "
                "rate need the pressure-level data."}
    lbls = last.get("labels", {})
    by = {}
    for r in last["rows"]:
        by.setdefault(r["trajectory"], []).append(r)
    tids = list(by.keys())
    sel_tid = None
    for tid in tids:
        if sel is not None and (str(tid) == str(sel) or str(lbls.get(tid, tid)) == str(sel)):
            sel_tid = tid; break
    if sel_tid is None:
        sel_tid = tids[0]
    seq = sorted(by[sel_tid], key=lambda r: r.get("age_h", 0), reverse=True)
    start_dt = dt.datetime(year, mm, dd, hh)
    want = {}                                   # (date,time) -> [(idx, lat, lon)]
    for idx, r in enumerate(seq):
        di, ti = _snap_dt(start_dt, r["age_h"])
        want.setdefault((di, ti), []).append((idx, r["latitude"], r["longitude"]))
    store = [dict() for _ in seq]               # idx -> {level: {sn: val}}
    max_dt = max(k[0] for k in want) if want else 0
    with _LOCK:
        with open(path3d, "rb") as f:
            while True:
                gid = ec.codes_grib_new_from_file(f)
                if gid is None:
                    break
                d = ec.codes_get(gid, "validityDate")
                if d > max_dt:
                    ec.codes_release(gid); break
                sn = ec.codes_get(gid, "shortName")
                if sn in ("t", "u", "v", "z"):
                    lv = ec.codes_get(gid, "level")
                    if lv >= 700:                            # lower troposphere
                        t = ec.codes_get(gid, "validityTime")
                        pts = want.get((d, t))
                        if pts:
                            for (idx, lat, lon) in pts:
                                val = ec.codes_grib_find_nearest(gid, lat, lon)[0]["value"]
                                store[idx].setdefault(lv, {})[sn] = val
                ec.codes_release(gid)
    rows = []; n_stable = 0; n_valid = 0
    for idx, r in enumerate(seq):
        levs = []
        for p, vv in store[idx].items():
            if all(k in vv for k in ("t", "u", "v", "z")):
                h = vv["z"] / 9.80665
                th = vv["t"] * (1000.0 / p) ** 0.2857
                levs.append({"PRES": p, "HGTS": round(h, 1), "TEMP": round(vv["t"], 2),
                             "TPOT": round(th, 2), "UWND": round(vv["u"], 2),
                             "VWND": round(vv["v"], 2)})
        levs.sort(key=lambda x: x["HGTS"])
        ri, ri_cls = bulk_richardson(levs)
        elr, elr_cls = env_lapse_rate(levs)
        # stable if Ri >= 0.25 (primary) else sub-adiabatic lapse rate (<5.5 K/km)
        if ri is not None:
            stable = ri >= 0.25
        elif elr is not None:
            stable = elr < 5.5
        else:
            stable = None
        if stable is not None:
            n_valid += 1
            if stable:
                n_stable += 1
        rows.append({"age_h": round(float(r.get("age_h", 0)), 1),
                     "lat": round(r["latitude"], 3), "lon": round(r["longitude"], 3),
                     "elev": round(float(r.get("elevation_m", 0.0)), 0),
                     "ri": ri, "ri_class": ri_cls, "elr": elr, "elr_class": elr_cls,
                     "stable": bool(stable) if stable is not None else None,
                     "verdict": ("STABIL" if stable else "tidak stabil") if stable is not None else "n/a"})
    if not any(r["ri"] is not None or r["elr"] is not None for r in rows):
        return {"error": "Could not build vertical profiles along this trajectory "
                "(3-D data may not cover the path/time)."}
    png = RD.plot_traj_stability(rows, label=str(lbls.get(sel_tid, sel_tid)))
    return {"ok": True, "rows": rows, "selected": str(sel_tid),
            "locations": [{"id": str(t), "name": str(lbls.get(t, t))} for t in tids],
            "n": len(rows), "n_valid": n_valid, "n_stable": n_stable,
            "overall": ("STABIL" if (n_valid and n_stable >= n_valid / 2.0) else "tidak stabil"),
            "fig": "data:image/png;base64," + base64.b64encode(png).decode()}


def _run_cluster_ensemble_series(src_lat, src_lon, src_elev, starts, run_hours,
                                 source, timeout=600, template=None):
    """Run one full trajectory for every launch time for one met dataset."""
    tpl = template or TRAJ.read_control_template(traj_template_path())
    expected = abs(int(run_hours)) + 1
    trajectories = {}; failures = []
    for launch in starts:
        stamp = launch.strftime("%Y%m%d%H")
        end = launch + datetime.timedelta(hours=int(run_hours))
        lo, hi = (launch, end) if launch <= end else (end, launch)
        met_files = met_files_for(source, lo, hi)
        missing = [os.path.join(folder, filename) for folder, filename in met_files
                   if not os.path.exists(os.path.join(folder, filename))]
        if missing:
            failures.append({"start": stamp, "error": "missing met: " + ", ".join(missing)})
            continue
        outfile = f"tdump_ensemble_{source}_{stamp}"
        path = os.path.join(HYSPLIT_WORKING, outfile)
        try:
            if os.path.exists(path):
                os.remove(path)
            control, _ = TRAJ.build_control(
                launch.year, launch.month, launch.day, launch.hour,
                [(src_lat, src_lon, src_elev)], int(run_hours), tpl,
                outfile=outfile, met_files=met_files)
            with open(HYSPLIT_CONTROL, "w", encoding="utf-8") as fh:
                fh.write(control)
            if os.path.exists(SETUP_CFG):
                os.remove(SETUP_CFG)
            ok, log = TRAJ.run_hysplit(HYSPLIT_WORKING, HYSPLIT_EXE,
                                       timeout=timeout, output_file=outfile)
            if not ok or not os.path.exists(path):
                failures.append({"start": stamp,
                                 "error": (log or "no tdump")[-700:]})
                continue
            rows = sorted(TRAJ.clean_tdump(TRAJ.parse_tdump(path)),
                          key=lambda row: abs(float(row["age_h"])))
            if len(rows) < expected:
                failures.append({"start": stamp,
                                 "error": f"incomplete {len(rows)}/{expected} points"})
                continue
            rows = rows[:expected]
            for row in rows:
                row["trajectory"] = 1
            trajectories[stamp] = rows
        except Exception as exc:
            failures.append({"start": stamp, "error": str(exc)})
        finally:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
    return trajectories, failures


def _cluster_ensemble_member_diagnostics(rows):
    """Summarise one dataset member from the HYSPLIT trajectory geometry.

    HYSPLIT TDUMP does not necessarily contain U/V diagnostic fields.  To keep
    ERA5, GDAS and NCEP directly comparable, wind is therefore estimated from
    successive parcel displacement divided by trajectory-age interval.  WDIR
    follows the meteorological FROM convention and its spread is circular.
    """
    seq = sorted(list(rows or []), key=lambda row: abs(float(row.get("age_h", 0))))
    if len(seq) < 2:
        return None
    start = seq[0]; end = seq[-1]
    speeds = []; from_directions = []
    for first, second in zip(seq[:-1], seq[1:]):
        delta_age_h = float(second.get("age_h", 0)) - float(first.get("age_h", 0))
        dt_h = abs(delta_age_h)
        if not np.isfinite(dt_h) or dt_h <= 0:
            continue
        lat0, lon0 = float(first["latitude"]), float(first["longitude"])
        lat1, lon1 = float(second["latitude"]), float(second["longitude"])
        mean_lat = math.radians((lat0 + lat1) * .5)
        dx_m = (lon1 - lon0) * 111320.0 * math.cos(mean_lat)
        dy_m = (lat1 - lat0) * 110570.0
        # A backward trajectory moves from the source into earlier positions;
        # reverse that displacement to recover chronological air motion.
        chronological_sign = 1.0 if delta_age_h > 0 else -1.0
        u = chronological_sign * dx_m / (dt_h * 3600.0)
        v = chronological_sign * dy_m / (dt_h * 3600.0)
        speed = math.hypot(u, v)
        if not all(np.isfinite(value) for value in (u, v, speed)):
            continue
        speeds.append(speed)
        transport_to = (math.degrees(math.atan2(u, v)) + 360.0) % 360.0
        from_directions.append((transport_to + 180.0) % 360.0)
    if not speeds:
        return None
    direction_to = RD.bearing_deg(float(start["latitude"]), float(start["longitude"]),
                                  float(end["latitude"]), float(end["longitude"]))
    theta = np.radians(np.asarray(from_directions, float))
    cmean = float(np.mean(np.cos(theta))); smean = float(np.mean(np.sin(theta)))
    resultant = float(math.hypot(cmean, smean))
    mean_wdir = (math.degrees(math.atan2(smean, cmean)) + 360.0) % 360.0
    circular_std = (math.degrees(math.sqrt(max(-2.0 * math.log(max(resultant, 1e-12)), 0.0)))
                    if resultant > 0 else 180.0)
    distance = RD.haversine_km(float(start["latitude"]), float(start["longitude"]),
                               float(end["latitude"]), float(end["longitude"]))
    return {
        "direction_angle_deg": round(direction_to, 2),
        "dominant_direction": _compass16(direction_to),
        "distance_from_source_km": round(float(distance), 2),
        "mean_wind_speed_ms": round(float(np.mean(speeds)), 3),
        "std_wind_speed_ms": round(float(np.std(speeds, ddof=1)), 3)
            if len(speeds) > 1 else 0.0,
        "mean_wdir_deg": round(mean_wdir, 2),
        "circular_std_wdir_deg": round(min(circular_std, 180.0), 2),
        "n_segments": len(speeds),
        "direction_convention": "transport TO; WDIR meteorological FROM",
        "wind_method": "trajectory segment displacement / age interval",
    }


def _plot_cluster_ensemble_parallelism(records, source_name):
    """Plot readable short-term values and the overall ensemble trend.

    Raw launch-to-launch indices can be very noisy and used to obscure the
    signal for year-long campaigns.  The centred rolling window is determined
    from the actual launch interval, so it represents roughly one month for a
    long record and a proportionally shorter period for a short campaign.
    """
    import matplotlib.dates as mdates

    ordered = sorted(records, key=lambda row: row.get("start", ""))
    times = [datetime.datetime.strptime(row["start"], "%Y%m%d%H") for row in ordered]
    n_dates = len(times)

    # Select a time-aware smoothing scale.  A long campaign uses an
    # approximately 30-day window; a short campaign uses about one eighth of
    # its span.  Keeping the window odd makes the rolling value truly centred.
    if n_dates > 1:
        step_hours = np.asarray([(b - a).total_seconds() / 3600.0
                                 for a, b in zip(times[:-1], times[1:])], float)
        step_hours = step_hours[np.isfinite(step_hours) & (step_hours > 0)]
        median_step_h = float(np.median(step_hours)) if step_hours.size else 24.0
        span_days = max((times[-1] - times[0]).total_seconds() / 86400.0, 0.0)
    else:
        median_step_h, span_days = 24.0, 0.0
    target_days = min(30.0, max(3.0, span_days / 8.0))
    rolling_window = int(round(target_days * 24.0 / max(median_step_h, 1e-6)))
    rolling_window = max(3, min(rolling_window, max(n_dates, 3), 181))
    if rolling_window % 2 == 0:
        rolling_window = rolling_window + 1 if rolling_window < n_dates else rolling_window - 1
    rolling_window = max(1, rolling_window)
    actual_window_days = rolling_window * median_step_h / 24.0

    def rolling_stats(values):
        values = np.asarray(values, float)
        means = np.full(values.shape, np.nan, dtype=float)
        medians = np.full(values.shape, np.nan, dtype=float)
        stds = np.full(values.shape, np.nan, dtype=float)
        half = rolling_window // 2
        min_valid = max(2, int(math.ceil(rolling_window * .35)))
        for idx in range(values.size):
            lo, hi = max(0, idx - half), min(values.size, idx + half + 1)
            sample = values[lo:hi]
            sample = sample[np.isfinite(sample)]
            # Allow the naturally shorter window at both ends of the series.
            required = min(min_valid, max(2, hi - lo))
            if sample.size >= required or (values.size < 3 and sample.size):
                means[idx] = float(np.mean(sample))
                medians[idx] = float(np.median(sample))
                stds[idx] = float(np.std(sample, ddof=1)) if sample.size > 1 else 0.0
        return means, medians, stds

    styles = [("ERA5 / GDAS", "#176b87"),
              ("ERA5 / NCEP", "#d27a27"),
              ("GDAS / NCEP", "#76518f")]
    fig, (ax_pair, ax_consensus) = plt.subplots(
        2, 1, figsize=(12.0, 7.8), dpi=125, sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": .10})

    # Panel A: retain raw evidence as faint points/lines and emphasize only the
    # robust rolling median.  This makes pair-specific changes comparable.
    marker_every = max(1, n_dates // 100)
    for key, color in styles:
        values = np.asarray([row.get("indices", {}).get(key, np.nan)
                             for row in ordered], float)
        if not np.isfinite(values).any():
            continue
        _, trend_median, _ = rolling_stats(values)
        ax_pair.plot(times, values, color=color, lw=.55, alpha=.20,
                     marker="o", markevery=marker_every, ms=2.0)
        ax_pair.plot(times, trend_median, color=color, lw=2.15,
                     label=f"{key} — rolling median")
    ax_pair.axhline(.5, color="#586974", ls="--", lw=1.0, alpha=.75,
                    label="Neutral reference (0.50)")
    ax_pair.set_title(f"Meteorological ensemble trajectory agreement — {source_name}",
                      fontsize=13, fontweight="bold", pad=10)
    ax_pair.set_ylabel("Pairwise parallelism\nindex (0–1)")
    ax_pair.text(.012, .94, "A  Pairwise comparison", transform=ax_pair.transAxes,
                 va="top", fontsize=9.5, fontweight="bold", color="#263840")
    ax_pair.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True,
                   framealpha=.92)

    # Panel B: the three-way index is the overall ensemble consensus.  A
    # rolling mean and ±1 SD envelope expose sustained agreement and its
    # temporal variability without concealing individual launch dates.
    consensus = np.asarray([
        row.get("indices", {}).get("ERA5 + GDAS + NCEP", np.nan)
        for row in ordered], float)
    trend_mean, _, trend_std = rolling_stats(consensus)
    valid = np.isfinite(consensus)
    if valid.any():
        ax_consensus.scatter(np.asarray(times)[valid], consensus[valid], s=10,
                             color="#8d302d", alpha=.18, edgecolors="none",
                             label="Individual launch date")
        band_valid = np.isfinite(trend_mean) & np.isfinite(trend_std)
        lower = np.clip(trend_mean - trend_std, 0.0, 1.0)
        upper = np.clip(trend_mean + trend_std, 0.0, 1.0)
        ax_consensus.fill_between(times, lower, upper, where=band_valid,
                                  color="#d8877d", alpha=.25,
                                  label="Rolling mean ±1 SD")
        ax_consensus.plot(times, trend_mean, color="#a51f24", lw=2.55,
                          label="Three-dataset rolling mean")
        overall_mean = float(np.nanmean(consensus))
        overall_std = float(np.nanstd(consensus, ddof=1)) if valid.sum() > 1 else 0.0
        ax_consensus.axhline(overall_mean, color="#253c56", ls="--", lw=1.35,
                             label=f"Overall mean {overall_mean:.3f}")
        summary = (f"n = {int(valid.sum()):,} complete launches   |   overall "
                   f"mean ± SD = {overall_mean:.3f} ± {overall_std:.3f}")
    else:
        summary = "No complete three-dataset launch dates"
    ax_consensus.axhline(.5, color="#586974", ls=":", lw=1.0, alpha=.75)
    ax_consensus.set_ylabel("Three-dataset consensus\nindex (0–1)")
    ax_consensus.set_xlabel("Trajectory launch date (UTC)")
    ax_consensus.text(.012, .94, "B  Overall ensemble trend", transform=ax_consensus.transAxes,
                      va="top", fontsize=9.5, fontweight="bold", color="#263840")
    ax_consensus.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True,
                        framealpha=.92)

    for ax in (ax_pair, ax_consensus):
        ax.set_ylim(-.03, 1.03)
        ax.set_yticks(np.arange(0.0, 1.01, .2))
        ax.grid(axis="y", color="#a9b6bc", alpha=.32, lw=.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    ax_consensus.xaxis.set_major_locator(locator)
    ax_consensus.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.text(.5, .018,
             f"Trend window: {rolling_window} launch dates (~{actual_window_days:.1f} days)   |   "
             f"Faint points/lines show unsmoothed values   |   {summary}",
             ha="center", va="bottom", fontsize=8.5, color="#43545c")
    fig.subplots_adjust(left=.105, right=.985, top=.93, bottom=.105)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()


def cluster_ensemble_run(src_lat, src_lon, src_elev, source_name,
                         start_stamp, end_stamp, every_h, run_hours,
                         max_runs=None, timeout=600):
    """Multi-date trajectory comparison using ERA5, GDAS and NCEP."""
    try:
        start = datetime.datetime.strptime(start_stamp, "%Y%m%d%H")
        end = datetime.datetime.strptime(end_stamp, "%Y%m%d%H")
    except ValueError:
        return {"error": "Start/end time must be YYYYMMDDHH."}
    if end < start:
        start, end = end, start
    every_h = max(1, int(every_h)); starts = []
    launch = start
    while launch <= end:
        starts.append(launch); launch += datetime.timedelta(hours=every_h)
    if max_runs is not None and int(max_runs) > 0 and len(starts) > int(max_runs):
        return {"error": f"Too many launch dates ({len(starts)} > {max_runs})."}
    control_backup = open(HYSPLIT_CONTROL, "rb").read() if os.path.exists(HYSPLIT_CONTROL) else None
    setup_backup = open(SETUP_CFG, "rb").read() if os.path.exists(SETUP_CFG) else None
    import gc
    records = []
    failures = {source: [] for source in ENSEMBLE_MET_SOURCES}
    failure_counts = {source: 0 for source in ENSEMBLE_MET_SOURCES}
    completed_by_source = {source: 0 for source in ENSEMBLE_MET_SOURCES}
    raw_trajectory_rows_retained = 0
    trajectory_template = TRAJ.read_control_template(traj_template_path())
    try:
        # Memory-bounded stream: hold at most one launch date (three members),
        # calculate its diagnostics/parallelism, then discard every raw point.
        for launch_index, launch in enumerate(starts, 1):
            stamp = launch.strftime("%Y%m%d%H")
            member_rows = {}
            for source in ENSEMBLE_MET_SOURCES:
                one_series, one_failures = _run_cluster_ensemble_series(
                    src_lat, src_lon, src_elev, [launch], run_hours, source, timeout,
                    template=trajectory_template)
                member = one_series.pop(stamp, None)
                one_series.clear()
                if member:
                    member_rows[source] = member
                    completed_by_source[source] += 1
                else:
                    failure_counts[source] += 1
                    # Preserve a bounded diagnostic sample, not thousands of
                    # repeated executable logs, in the response.
                    if len(failures[source]) < 100:
                        failures[source].extend(one_failures[:1])

            indices = {}; dataset_metrics = {}
            for source, rows in member_rows.items():
                diagnostic = _cluster_ensemble_member_diagnostics(rows)
                if diagnostic:
                    dataset_metrics[source] = diagnostic
            for source_a, source_b in (("ERA5", "GDAS"), ("ERA5", "NCEP"),
                                       ("GDAS", "NCEP")):
                if source_a in member_rows and source_b in member_rows:
                    metric = _trajectory_pair_metrics(member_rows[source_a],
                                                       member_rows[source_b])
                    if metric and metric.get("parallelism_index") is not None:
                        label = source_a + " / " + source_b
                        indices[label] = round(metric["parallelism_index"], 4)
            values = list(indices.values())
            indices["ERA5 + GDAS + NCEP"] = round(float(np.mean(values)), 4) \
                if len(values) == 3 else None
            records.append({
                "start": stamp, "start_label": launch.strftime("%Y-%m-%d %H UTC"),
                "indices": indices,
                "dataset_metrics": dataset_metrics,
                "available": [source for source in ENSEMBLE_MET_SOURCES
                              if source in member_rows],
            })
            member_rows.clear()
            if launch_index % 25 == 0:
                gc.collect()
    finally:
        if control_backup is not None:
            with open(HYSPLIT_CONTROL, "wb") as fh:
                fh.write(control_backup)
        if setup_backup is not None:
            with open(SETUP_CFG, "wb") as fh:
                fh.write(setup_backup)
        elif os.path.exists(SETUP_CFG):
            try:
                os.remove(SETUP_CFG)
            except Exception:
                pass
        cleanup_hysplit_transients()
    gc_collected = gc.collect()
    complete = [row for row in records
                if row["indices"].get("ERA5 + GDAS + NCEP") is not None]
    if not complete:
        return {"error": "No launch date completed for all three meteorological datasets.",
                "failures": failures, "records": records}
    three_way = [row["indices"]["ERA5 + GDAS + NCEP"] for row in complete]
    png = _plot_cluster_ensemble_parallelism(records, source_name)
    response = {"ok": True, "source_name": source_name, "n_planned": len(starts),
                "n_complete_three_way": len(complete),
                "completed_by_source": completed_by_source,
                "failure_counts": failure_counts,
                "mean_parallelism": round(float(np.mean(three_way)), 4),
                "min_parallelism": round(float(np.min(three_way)), 4),
                "max_parallelism": round(float(np.max(three_way)), 4),
                "records": records, "failures": failures,
                "member_metric_method": {
                    "direction_angle": "great-circle source-to-endpoint trajectory bearing (TO)",
                    "dominant_direction": "16-point compass sector of direction angle",
                    "distance": "great-circle source-to-endpoint distance",
                    "wind_speed": "mean +/- sample SD of segment displacement / age interval",
                    "wind_direction": "circular mean +/- circular SD, meteorological FROM convention",
                },
                "ram_management": {
                    "mode": "stream one launch date across three datasets",
                    "raw_trajectory_rows_retained": raw_trajectory_rows_retained,
                    "failure_log_samples_per_dataset": 100,
                    "gc_collected": int(gc_collected),
                    "hard_launch_limit": int(max_runs) if max_runs and int(max_runs) > 0 else None,
                },
                "fig": "data:image/png;base64," + base64.b64encode(png).decode()}
    return response


def write_cluster_info_txt(path, start_dt, end_dt, every_h, met_source,
                           method_name, best_k, direction_summary):
    """Persist one human-readable clustering-campaign summary."""
    ds = direction_summary or {}
    dominant = ds.get("dominant") or "NA"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"Date range : {start_dt:%Y-%m-%d %H:%M} UTC to "
                 f"{end_dt:%Y-%m-%d %H:%M} UTC\n")
        fh.write(f"Hours interval : {int(every_h)}\n")
        fh.write(f"Met input : {met_source}\n")
        fh.write(f"Method : {method_name}\n")
        fh.write(f"Optimum cluster : {int(best_k)}\n")
        fh.write(f"Summary Direction : Dominant {dominant}\n")
        fh.write("\nDirection breakdown\n")
        clusters = ds.get("clusters") or []
        fh.write("DIRECTION  COUNT  PERCENT" +
                 "".join(f"  CLUSTER_{c}" for c in clusters) + "\n")
        for row in ds.get("sectors") or []:
            fh.write(f"{str(row.get('sector', '')):<9}  "
                     f"{int(row.get('count', 0)):5d}  "
                     f"{float(row.get('pct', 0.0)):7.1f}" +
                     "".join(f"  {int(v):9d}" for v in row.get("by_cluster", [])) + "\n")
        fh.write(f"TOTAL      {int(ds.get('total', 0)):5d}    100.0\n")


def list_trajectory_txt_archives():
    """List NPP/met TDUMP archives, retaining legacy NPP/TDUMP support."""
    import re
    root = os.path.join(CLUSTER_OUT, "Trajectory_TXT")
    out = []
    if not os.path.isdir(root):
        return {"ok": True, "root": root, "archives": out}
    def append_archive(npp_name, met_name, relative_folder, tdump_dir):
        stamps = []
        for item in os.scandir(tdump_dir):
            m = re.fullmatch(r"(\d{8})_(\d{2})\.txt", item.name) if item.is_file() else None
            if m:
                stamps.append(m.group(1) + m.group(2))
        if stamps:
            stamps.sort()
            out.append({"name": npp_name, "met": met_name,
                        "folder": relative_folder.replace("\\", "/"),
                        "label": f"{npp_name} / {met_name}", "count": len(stamps),
                        "start": stamps[0], "end": stamps[-1]})

    for entry in os.scandir(root):
        if not entry.is_dir():
            continue
        # Old layout: Trajectory_TXT/NPP/TDUMP
        legacy_tdump = os.path.join(entry.path, "TDUMP")
        if os.path.isdir(legacy_tdump):
            append_archive(entry.name, "Legacy", entry.name, legacy_tdump)
        # New layout: Trajectory_TXT/NPP/MET/TDUMP
        for met_entry in os.scandir(entry.path):
            met_tdump = os.path.join(met_entry.path, "TDUMP") if met_entry.is_dir() else ""
            if met_entry.is_dir() and met_entry.name not in ("TDUMP", "ClusterInfo") \
                    and os.path.isdir(met_tdump):
                append_archive(entry.name, met_entry.name,
                               os.path.join(entry.name, met_entry.name), met_tdump)
    out.sort(key=lambda row: (row["name"].lower(), row["met"].lower()))
    return {"ok": True, "root": root, "archives": out}


def cluster_run(src_lat, src_lon, src_elev, start_stamp, end_stamp,
                every_h, run_hours, source='ERA5', max_runs=None,
                receptor_country="Malaysia", relate_weather=False,
                cluster_method="hysplit", cluster_kmax=8, cluster_final_k=0,
                source_name="NPP", archive_tdump=False, archive_cluster_info=False,
                import_data=False, import_folder=None, perform_clustering=True,
                progress_id=None):
    """Loop HYSPLIT: satu trajektori setiap `every_h` jam dari start ke end,
    semua dari satu sumber. Simpan tdumpYYYYMMDDHH, kemudian cluster."""
    import datetime as dt, shutil, concurrent.futures, time
    def progress(stage, message, stamp=None, status="info", current=None,
                 total=None, done=False):
        update_cluster_progress(progress_id, stage, message, stamp=stamp,
                                status=status, current=current, total=total, done=done)

    progress("setup", "Validating trajectory date range and clustering settings.")
    _CLUSTER_CACHE.clear()
    if not import_data and not os.path.exists(HYSPLIT_CONTROL):
        progress("error", "HYSPLIT CONTROL template was not found.",
                 status="error", done=True)
        return {"error": "CONTROL template not found in hysplit4/working."}
    tpl = None if import_data else TRAJ.read_control_template(traj_template_path())
    try:
        sdt = dt.datetime.strptime(start_stamp, "%Y%m%d%H")
        edt = dt.datetime.strptime(end_stamp, "%Y%m%d%H")
    except ValueError:
        progress("error", "Start/end time is invalid; expected YYYYMMDDHH.",
                 status="error", done=True)
        return {"error": "Start/end time must be YYYYMMDDHH."}
    if edt < sdt:
        sdt, edt = edt, sdt
    every_h = max(1, int(every_h))
    n_steps = int((edt - sdt).total_seconds() // 3600 // every_h) + 1
    progress("setup", f"Prepared {n_steps} trajectory iteration(s), every {every_h} h.",
             current=0, total=n_steps)
    if max_runs is not None and int(max_runs) > 0 and n_steps > int(max_runs):
        progress("error", f"Planned trajectories exceed the limit ({n_steps} > {max_runs}).",
                 status="error", done=True)
        return {"error": f"Too many runs ({n_steps} > {max_runs}). "
                "Increase the interval or shorten the window."}
    os.makedirs(CLUSTER_OUT, exist_ok=True)
    safe_source = "".join(c if (c.isalnum() or c in "-_") else "_"
                          for c in str(source_name or "NPP"))
    safe_met_source = "".join(c if (c.isalnum() or c in "-_") else "_"
                              for c in str(source or "ERA5"))
    import_tdump_dir = None
    selected_archive_root = None
    selected_archive_label = None
    if import_data:
        progress("import", "Scanning archived TDUMP folder for matching dates.")
        archive_base = os.path.realpath(os.path.join(CLUSTER_OUT, "Trajectory_TXT"))
        raw_folder = str(import_folder or "").strip().replace("\\", "/")
        folder_parts = [part for part in raw_folder.split("/") if part]
        valid_parts = (len(folder_parts) in (1, 2) and
                       all(part not in (".", "..") and os.path.basename(part) == part
                           for part in folder_parts))
        selected_archive_root = os.path.realpath(
            os.path.join(archive_base, *folder_parts)) if valid_parts else ""
        import_tdump_dir = (os.path.realpath(os.path.join(selected_archive_root, "TDUMP"))
                            if selected_archive_root else "")
        try:
            inside_archive = os.path.commonpath([archive_base, import_tdump_dir]) == archive_base
        except ValueError:
            inside_archive = False
        if not valid_parts or not inside_archive or not os.path.isdir(import_tdump_dir):
            progress("error", "Selected trajectory archive is invalid.",
                     status="error", done=True)
            return {"error": "Selected trajectory archive is invalid or outside "
                    "cluster_output/Trajectory_TXT."}
        # Keep any new ClusterInfo output beside the archive actually imported,
        # even if the dashboard's station dropdown currently shows another NPP.
        safe_source = folder_parts[0]
        safe_met_source = folder_parts[1] if len(folder_parts) == 2 else "Legacy"
        selected_archive_label = "/".join(folder_parts)
    tdump_archive_dir = None
    cluster_info_dir = None
    tdump_archive_files = 0
    tdump_archive_errors = []
    if archive_tdump or archive_cluster_info:
        archive_root = (selected_archive_root if import_data else
                        os.path.join(CLUSTER_OUT, "Trajectory_TXT",
                                     safe_source, safe_met_source))
        if archive_tdump:
            tdump_archive_dir = os.path.join(archive_root, "TDUMP")
            os.makedirs(tdump_archive_dir, exist_ok=True)
        if archive_cluster_info:
            cluster_info_dir = os.path.join(archive_root, "ClusterInfo")
            os.makedirs(cluster_info_dir, exist_ok=True)
    # A new clustering request supersedes prior generated endpoints. Remove
    # only timestamp-named tdumps, never saved CSV/PNG reports or test files.
    import re
    progress("cleanup", "Clearing stale temporary trajectory files from the previous run.")
    cluster_cleanup_count = 0; cluster_cleanup_bytes = 0
    for folder in (CLUSTER_OUT, HYSPLIT_WORKING):
        if not os.path.isdir(folder):
            continue
        for entry in os.scandir(folder):
            if not entry.is_file() or not re.fullmatch(r"tdump\d{10}", entry.name):
                continue
            try:
                cluster_cleanup_bytes += entry.stat().st_size
                os.remove(entry.path); cluster_cleanup_count += 1
            except OSError:
                pass
    progress("cleanup", f"Temporary cleanup complete: {cluster_cleanup_count} file(s) removed.",
             status="complete")
    expected = abs(int(run_hours)) + 1     # fresh HYSPLIT expected endpoint count
    effective_run_hours = int(run_hours)
    rows_by_traj = {}; saved = []; fails = []; fail_logs = []; tdumps = []; short = 0; starts = {}
    tdump_by_id = {}
    t = sdt; tid = 0
    import_performance = {"workers": 0, "files_scanned": 0,
                          "selected_files": 0, "parse_seconds": 0.0}
    import_missing_count = 0
    if import_data:
        selected_files = []
        scanned_files = 0
        for entry in os.scandir(import_tdump_dir):
            if not entry.is_file():
                continue
            scanned_files += 1
            match = re.fullmatch(r"(\d{8})_(\d{2})\.txt", entry.name)
            if not match:
                continue
            try:
                launch = dt.datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H")
            except ValueError:
                continue
            delta_h = int((launch - sdt).total_seconds() // 3600)
            if sdt <= launch <= edt and delta_h % every_h == 0:
                selected_files.append((launch, launch.strftime("%Y%m%d%H"), entry.path))
        selected_files.sort(key=lambda row: row[0])
        selected_stamps = {row[1] for row in selected_files}
        import_missing_count = max(0, n_steps - len(selected_files))
        if import_missing_count:
            probe = sdt
            while probe <= edt and len(fails) < 8:
                stamp = probe.strftime("%Y%m%d%H")
                if stamp not in selected_stamps:
                    fails.append(stamp)
                    fail_logs.append(f"{stamp}: archived TDUMP file is missing")
                probe += dt.timedelta(hours=every_h)

        def read_archived(item):
            launch, stamp, tdpath = item
            try:
                rows = sorted(TRAJ.clean_tdump(TRAJ.parse_tdump(tdpath)),
                              key=lambda row: abs(float(row["age_h"])))
                return launch, stamp, tdpath, rows, None
            except Exception as exc:
                return launch, stamp, tdpath, [], str(exc)

        imported = []
        parse_started = time.perf_counter()
        worker_count = min(4, len(selected_files)) if selected_files else 0
        progress("import", f"Reading {len(selected_files)} selected TDUMP file(s) with "
                 f"{max(worker_count, 1)} reader(s).", current=0,
                 total=max(len(selected_files), 1))
        if worker_count > 1:
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=worker_count, thread_name_prefix="tdump-read") as pool:
                parsed_files = pool.map(read_archived, selected_files)
                for read_index, (launch, stamp, tdpath, rows, error) in enumerate(parsed_files, 1):
                    if rows:
                        imported.append((launch, stamp, tdpath, rows))
                    else:
                        import_missing_count += 1
                        if len(fails) < 8:
                            fails.append(stamp)
                        if error and len(fail_logs) < 8:
                            fail_logs.append(f"{stamp}: could not read archived TDUMP: {error}")
                    progress("import", "TDUMP loaded." if rows else "TDUMP could not be read.",
                             launch.strftime("%Y-%m-%d %H:%M"),
                             status="complete" if rows else "error",
                             current=read_index, total=max(len(selected_files), 1))
        else:
            for read_index, item in enumerate(selected_files, 1):
                launch, stamp, tdpath, rows, error = read_archived(item)
                if rows:
                    imported.append((launch, stamp, tdpath, rows))
                else:
                    import_missing_count += 1
                    if len(fails) < 8:
                        fails.append(stamp)
                    if error and len(fail_logs) < 8:
                        fail_logs.append(f"{stamp}: could not read archived TDUMP: {error}")
                progress("import", "TDUMP loaded." if rows else "TDUMP could not be read.",
                         launch.strftime("%Y-%m-%d %H:%M"),
                         status="complete" if rows else "error",
                         current=read_index, total=max(len(selected_files), 1))
        import_performance = {"workers": worker_count,
                              "files_scanned": scanned_files,
                              "selected_files": len(selected_files),
                              "parse_seconds": round(time.perf_counter() - parse_started, 3)}
        # Imported runs are selected only by date range and launch interval.
        # Infer the common full length from the modal endpoint count rather
        # than applying the current Run-hours UI value to historical files.
        if imported:
            length_counts = {}
            for _t, _stamp, _path, _rows in imported:
                length_counts[len(_rows)] = length_counts.get(len(_rows), 0) + 1
            expected = max(length_counts, key=lambda n: (length_counts[n], n))
            representative = next(rows for _, _, _, rows in imported if len(rows) == expected)
            effective_run_hours = int(round(max(abs(float(r.get("age_h", 0.0)))
                                                for r in representative)))
            for launch, stamp, tdpath, rows in imported:
                if len(rows) != expected:
                    short += 1
                    continue
                tid += 1
                for row in rows:
                    row["trajectory"] = tid
                rows_by_traj[tid] = rows
                starts[tid] = launch
                tdump_by_id[tid] = tdpath
                saved.append(os.path.basename(tdpath))
            if rows_by_traj:
                source_row = min(rows_by_traj[min(rows_by_traj)],
                                 key=lambda row: abs(float(row.get("age_h", 0.0))))
                src_lat = float(source_row["latitude"])
                src_lon = float(source_row["longitude"])
    run_index = 0
    while not import_data and t <= edt:
        run_index += 1
        stamp = t.strftime("%Y%m%d%H")
        display_stamp = t.strftime("%Y-%m-%d %H:%M")
        progress("trajectory", "Checking meteorological inputs for this trajectory.",
                 display_stamp, current=run_index, total=n_steps)
        _e = t + dt.timedelta(hours=run_hours)
        _lo, _hi = (t, _e) if t <= _e else (_e, t)
        _mf = met_files_for(source, _lo, _hi)
        missing_met = [os.path.join(d, fn) for d, fn in _mf
                       if not os.path.exists(os.path.join(d, fn))]
        if missing_met:
            fails.append(stamp)
            fail_logs.append(f"{stamp}: missing meteorology file(s): " + ", ".join(missing_met))
            progress("trajectory", "FAILED — required meteorological file is missing.",
                     display_stamp, status="error", current=run_index, total=n_steps)
            t += dt.timedelta(hours=every_h)
            continue
        ctrl, met = TRAJ.build_control(t.year, t.month, t.day, t.hour,
                                       [(src_lat, src_lon, src_elev)], run_hours,
                                       tpl, outfile=f"tdump{stamp}", met_files=_mf)
        progress("trajectory", "Running HYSPLIT trajectory.", display_stamp,
                 status="running", current=run_index, total=n_steps)
        with open(HYSPLIT_CONTROL, "w", encoding="utf-8") as f:
            f.write(ctrl)
        try:
            if os.path.exists(SETUP_CFG):
                os.remove(SETUP_CFG)   # keep trajectory runs free of dispersion SETUP.CFG
        except Exception:
            pass
        ok, log = TRAJ.run_hysplit(HYSPLIT_WORKING, HYSPLIT_EXE,
                                   output_file=f"tdump{stamp}")
        tdpath = os.path.join(HYSPLIT_WORKING, f"tdump{stamp}")
        if ok and os.path.exists(tdpath):
            tdumps.append(tdpath)
            if archive_tdump:
                try:
                    date_file = f"{t:%Y%m%d}_{t:%H}.txt"
                    shutil.copy2(tdpath, os.path.join(tdump_archive_dir, date_file))
                    tdump_archive_files += 1
                except Exception as exc:
                    tdump_archive_errors.append(f"{stamp}: {exc}")
            rows = sorted(TRAJ.clean_tdump(TRAJ.parse_tdump(tdpath)),
                          key=lambda r: abs(r["age_h"]))
            # TAPIS: hanya trajektori panjang PENUH (== period per trajektori)
            if len(rows) >= expected:
                rows = rows[:expected]
                tid += 1
                for r in rows:
                    r["trajectory"] = tid
                rows_by_traj[tid] = rows
                starts[tid] = t
                # Use the working endpoint directly. The former duplicate copy
                # in cluster_output caused thousands of unnecessary files.
                tdump_by_id[tid] = tdpath
                saved.append(f"tdump{stamp}")
                progress("trajectory", f"COMPLETE — {len(rows)} trajectory points ready.",
                         display_stamp, status="complete", current=run_index, total=n_steps)
            elif rows:
                short += 1
                progress("trajectory", f"INCOMPLETE — only {len(rows)} of {expected} points.",
                         display_stamp, status="warning", current=run_index, total=n_steps)
        else:
            fails.append(stamp)
            fail_logs.append(f"{stamp}: " + ((log or "HYSPLIT produced no output").strip()[-1200:]))
            progress("trajectory", "FAILED — HYSPLIT produced no usable trajectory.",
                     display_stamp, status="error", current=run_index, total=n_steps)
        t += dt.timedelta(hours=every_h)
    minimum_trajectories = 2 if perform_clustering else 1
    if len(rows_by_traj) < minimum_trajectories:
        origin_note = ("read from the selected archive" if import_data else
                       "generated; HYSPLIT is Windows-only and the required ERAyymm met files must exist")
        error_message = f"Fewer than {minimum_trajectories} full-length trajectories " \
                        f"{origin_note} (need >={minimum_trajectories})."
        progress("error", error_message, status="error", done=True)
        return {"error": f"Fewer than {minimum_trajectories} full-length trajectories "
                f"{origin_note} (need >={minimum_trajectories}). "
                f"Short/incomplete trajectories dropped: {short}. "
                "Failed starts: " + ", ".join(fails[:8]),
                "n_ok": len(rows_by_traj),
                "import_data": {"enabled": bool(import_data),
                                "folder": import_tdump_dir,
                                "matched": len(rows_by_traj),
                                "missing": (import_missing_count if import_data else len(fails)),
                                "inferred_points": expected,
                                "inferred_run_hours": effective_run_hours,
                                "performance": import_performance},
                "tdump_archive": {"enabled": bool(archive_tdump),
                                  "folder": tdump_archive_dir,
                                  "files": tdump_archive_files,
                                  "cluster_info": None,
                                  "errors": tdump_archive_errors},
                "log": "\n\n".join(fail_logs[:4])}
    requested_cluster_method = str(cluster_method or "hysplit").strip().lower()
    method_fallback = None
    progress("clustering", (f"Running {requested_cluster_method} clustering on "
                             f"{len(rows_by_traj)} trajectories."
                             if perform_clustering else
                             "Clustering disabled — preparing trajectory-only analysis."))
    try:
        cluster_method = requested_cluster_method
        if not perform_clustering:
            res = {"n_traj": len(rows_by_traj), "best_k": None,
                   "curve": [], "pct_change": [], "validation_curve": [],
                   "method": "none", "method_name": "No clustering",
                   "method_distance": "", "selection_rule": "Clustering skipped by user",
                   "candidate_k": [], "eligible_candidate_k": [],
                   "maximum_clusters": None, "quality": {},
                   "official_hysplit": False, "hysplit_warning": None,
                   "clusters": [], "labels": {tid: 0 for tid in rows_by_traj}}
        elif (cluster_method in {"hysplit_raw", "hierarchical", "kmedoids_frechet"}
              and len(rows_by_traj) > {"hysplit_raw": 1200, "hierarchical": 1200,
                                      "kmedoids_frechet": 300}[cluster_method]):
            limit = {"hysplit_raw": 1200, "hierarchical": 1200,
                     "kmedoids_frechet": 300}[cluster_method]
            method_fallback = (f"{cluster_method} is quadratic above {limit} trajectories; "
                               f"used scalable K-means for all {len(rows_by_traj)} trajectories.")
            cluster_method = "kmeans"
            res = TC.cluster_trajectories_method(
                rows_by_traj, method="kmeans", kmax=max(2, int(cluster_kmax or 8)),
                final_k=int(cluster_final_k or 0))
            if not res.get("error"):
                res["method_name"] = "K-means — automatic large-dataset fallback"
                res["hysplit_warning"] = method_fallback
        elif cluster_method == "hysplit" and len(rows_by_traj) < 16:
            method_fallback = ("HYSPLIT Standard needs at least 16 complete trajectories; "
                               "used HYSPLIT raw for this short range.")
            cluster_method = "hysplit_raw"
            res = TC.cluster_trajectories(
                rows_by_traj, kmax=max(2, int(cluster_kmax or 8)))
            if not res.get("error"):
                res["method_name"] = "HYSPLIT raw — automatic short-range fallback"
                res["hysplit_warning"] = method_fallback
        elif cluster_method == "hysplit":
            res = TC.cluster_hysplit_official(
                rows_by_traj, tdump_by_id, effective_run_hours, HYSPLIT_EXEC, CLUSTER_OUT,
                final_k=int(cluster_final_k or 0))
        elif cluster_method == "hysplit_raw":
            # Preserve the dashboard's original Python clustering exactly:
            # raw lat/lon Ward-like TSV merging + custom merge-cost elbow.
            res = TC.cluster_trajectories(
                rows_by_traj, kmax=max(2, int(cluster_kmax or 8)))
        else:
            res = TC.cluster_trajectories_method(
                rows_by_traj, method=cluster_method,
                kmax=max(2, int(cluster_kmax or 8)),
                final_k=int(cluster_final_k or 0))
        if res.get("error"):
            progress("error", str(res.get("error")), status="error", done=True)
            return res
        progress("clustering", (f"CLUSTERING COMPLETE — selected k={res.get('best_k')}."
                                 if perform_clustering else
                                 "Trajectory-only preparation complete."),
                 status="complete")
    except (ValueError, IndexError, FloatingPointError, OSError, subprocess.SubprocessError) as exc:
        progress("error", f"Trajectory clustering failed: {exc}",
                 status="error", done=True)
        return {"error": f"Trajectory clustering failed: {exc}",
                "n_ok": len(rows_by_traj), "n_short": short}
    launch_weather = {}
    if relate_weather:
        progress("weather", f"Extracting launch weather for {len(rows_by_traj)} trajectories.")
        try:
            launch_weather = source_weather_at_times(
                starts.values(), src_lat, src_lon, include_stability=True)
            corr, corr_records = trajectory_weather_correlation(
                rows_by_traj, starts, res["labels"], src_lat, src_lon,
                receptor_country=receptor_country, weather=launch_weather)
            progress("weather", "Launch-weather correlation complete.", status="complete")
        except Exception as exc:
            corr = {"ok": False, "error": f"Weather correlation unavailable: {exc}"}
            corr_records = []
    else:
        corr = {"ok": False, "skipped": True,
                "error": "Weather analysis was not selected."}
        corr_records = []
    weather_relation = None
    if relate_weather:
        progress("path_weather", "Sampling weather throughout every trajectory pathway.")
        try:
            tgt = CAPITALS.get(receptor_country, MALAYSIA_TARGET)
            bbox = COUNTRY_BBOX.get(receptor_country)
            relation_samples = []; relation_outcomes = {}; launch_stability = {}
            for tid, seq0 in rows_by_traj.items():
                launch = starts.get(tid)
                if not launch:
                    continue
                scenario = launch.strftime("%Y-%m-%d %H:%M")
                launch_stability[scenario] = launch_weather.get(launch, {})
                seq = sorted(seq0, key=lambda r: abs(float(r.get("age_h", 0.0))))
                # ERA5 is sampled at 3-hour analysis slots. Retain only the
                # trajectory point closest to each slot instead of repeating
                # hourly lookups that resolve to the same weather time.
                slot_points = {}
                for point in seq:
                    age = float(point.get("age_h", 0.0))
                    parcel_time = launch + dt.timedelta(hours=age)
                    slot = _nearest_era5_slot(parcel_time)
                    delta = abs((parcel_time - slot).total_seconds())
                    if slot not in slot_points or delta < slot_points[slot][0]:
                        slot_points[slot] = (delta, point, age)
                for _slot, (_delta, point, age) in sorted(slot_points.items()):
                    relation_samples.append({"scenario": scenario,
                        "datetime": launch + dt.timedelta(hours=age),
                        "lat": float(point["latitude"]), "lon": float(point["longitude"]),
                        "trajectory": tid, "age_h": age})
                path_km = sum(RD.haversine_km(a["latitude"], a["longitude"],
                                               b["latitude"], b["longitude"])
                              for a, b in zip(seq[:-1], seq[1:]))
                end = seq[-1]
                heights = [float(r.get("elevation_m", 0.0)) for r in seq]
                inside = [abs(float(r.get("age_h", 0.0))) for r in seq
                          if bbox and bbox[0] <= float(r["latitude"]) <= bbox[1] and
                          bbox[2] <= float(r["longitude"]) <= bbox[3]]
                relation_outcomes[scenario] = {
                    "start_utc": scenario, "trajectory": tid,
                    "cluster": res["labels"].get(tid),
                    "reached": int(bool(inside)),
                    "arrival_h": min(inside) if inside else None,
                    "net_distance_km": RD.haversine_km(
                        src_lat, src_lon, end["latitude"], end["longitude"]),
                    "path_length_km": path_km,
                    "mean_height_m": float(np.mean(heights)),
                    "max_height_m": max(heights),
                    "endpoint_receptor_km": RD.haversine_km(
                        end["latitude"], end["longitude"], tgt[0], tgt[1])}
            weather_relation = build_weather_relation(
                relation_samples, relation_outcomes, "trajectory", receptor_country,
                launch_stability=launch_stability)
            progress("path_weather", "Trajectory-path weather analysis complete.",
                     status="complete")
        except Exception as exc:
            weather_relation = {"ok": False,
                "error": f"Relate-with-weather unavailable: {exc}",
                "kind": "trajectory", "country": receptor_country}
    cluster_location = str(safe_source if import_data else source_name)
    cluster_met_source = str(safe_met_source if safe_met_source != "Legacy" else source)
    _CLUSTER_CACHE["last"] = {"rows_by_traj": rows_by_traj, "result": res,
                              "src": (float(src_lat), float(src_lon)),
                              "location": cluster_location,
                              "met_source": cluster_met_source,
                              "trajectory_setup": {"start": start_stamp, "end": end_stamp,
                                                   "every_h": int(every_h),
                                                   "run_hours": int(effective_run_hours)},
                              "tag": f"{start_stamp}_{end_stamp}_{every_h}h",
                              "tdumps": tdumps, "tdump_by_id": tdump_by_id, "starts": starts,
                              "corr": corr, "corr_records": corr_records,
                              "weather_relation": weather_relation,
                              "import_data": {"enabled": bool(import_data),
                                              "folder": import_tdump_dir,
                                              "matched": len(rows_by_traj),
                                              "missing": (import_missing_count if import_data else len(fails)),
                                              "inferred_points": expected,
                                              "inferred_run_hours": effective_run_hours,
                                              "performance": import_performance},
                              "tdump_archive": {"enabled": bool(archive_tdump),
                                                "cluster_info_enabled": bool(archive_cluster_info),
                                                "folder": tdump_archive_dir,
                                                "files": tdump_archive_files,
                                                "errors": tdump_archive_errors},
                              "corr_receptor": receptor_country}
    try:
        register_risk_source(src_lat, src_lon, rows_by_traj, starts,
                             f"{start_stamp}_{end_stamp}_{every_h}h")
    except Exception as _e:
        print("register_risk_source failed:", _e)
    cmap_png = elbow_png = tl_png = None
    cluster_maps = []; dsum = []
    if perform_clustering:
        progress("figures", "Rendering all-cluster map, cluster slides and diagnostics.")
        try:
            cmap_png = TC.plot_clusters(rows_by_traj, res, base_dir=BASE_DIR)
            cluster_maps = [{"cluster": None, "label": "All clusters",
                             "src": "data:image/png;base64," +
                             base64.b64encode(cmap_png).decode()}]
            for cluster in res.get("clusters", []):
                cid = int(cluster["cluster"])
                cluster_maps.append({
                    "cluster": cid,
                    "label": f"Cluster {cid} — {cluster['n']} trajectories + main mean line",
                    "src": f"/api/cluster_map?cluster={cid}"})
            elbow_png = TC.plot_elbow(res)
            tl_png = TC.plot_timeline(res["labels"], starts, res["best_k"])
            dsum = TC.direction_summary(rows_by_traj, res["labels"])
            progress("figures", "Cluster maps and diagnostic figures complete.",
                     status="complete")
        except Exception as exc:
            progress("error", f"Result rendering failed: {exc}",
                     status="error", done=True)
            return {"error": f"Clustering completed but result rendering failed: {exc}",
                    "n_ok": len(rows_by_traj)}
    cluster_info = None
    if perform_clustering and archive_cluster_info and cluster_info_dir:
        progress("archive", "Saving ClusterInfo summary.")
        info_method = str(res.get("method_name") or res.get("method") or cluster_method)
        info_safe_method = "".join(c if (c.isalnum() or c in "-_") else "_"
                                   for c in str(res.get("method") or cluster_method))
        # One immutable summary per clustering execution. The execution date/time
        # prevents repeated clustering of the same trajectory range from silently
        # overwriting an earlier result.
        run_stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        info_name = f"{run_stamp}_{info_safe_method}.txt"
        duplicate = 2
        while os.path.exists(os.path.join(cluster_info_dir, info_name)):
            info_name = f"{run_stamp}_{info_safe_method}_{duplicate}.txt"
            duplicate += 1
        info_path = os.path.join(cluster_info_dir, info_name)
        try:
            info_met_source = (f"Imported TDUMP archive ({selected_archive_label})"
                               if import_data else source)
            write_cluster_info_txt(info_path, sdt, edt, every_h, info_met_source,
                                   info_method, res["best_k"], dsum)
            cluster_info = {"folder": cluster_info_dir,
                            "file": info_name, "path": info_path}
        except Exception as exc:
            tdump_archive_errors.append(f"ClusterInfo: {exc}")
    archive_result = {"enabled": bool(archive_tdump),
                      "cluster_info_enabled": bool(archive_cluster_info),
                      "folder": tdump_archive_dir,
                      "files": tdump_archive_files,
                      "cluster_info": cluster_info,
                      "errors": tdump_archive_errors}
    if _CLUSTER_CACHE.get("last"):
        _CLUSTER_CACHE["last"]["tdump_archive"] = archive_result
    progress("complete",
             f"All trajectory processing complete: {len(rows_by_traj)} full-length trajectories.",
             status="complete", done=True)
    return {"ok": True, "clustering_enabled": bool(perform_clustering),
            "requested_method": requested_cluster_method,
            "method_fallback": method_fallback,
            "n_traj": res["n_traj"], "best_k": res["best_k"],
            "curve": res["curve"], "pct_change": res.get("pct_change", []),
            "validation_curve": res.get("validation_curve", []),
            "method": res.get("method", cluster_method),
            "method_name": res.get("method_name", cluster_method),
            "method_distance": res.get("method_distance", ""),
            "selection_rule": res.get("selection_rule", ""),
            "candidate_k": res.get("candidate_k", []),
            "eligible_candidate_k": res.get("eligible_candidate_k", []),
            "maximum_clusters": res.get("maximum_clusters"),
            "quality": res.get("quality", {}),
            "official_hysplit": bool(res.get("official_hysplit")),
            "hysplit_warning": res.get("hysplit_warning"),
            "clusters": res["clusters"],
            "direction_summary": dsum,
            "corr": corr, "corr_receptor": receptor_country,
            "weather_relation": weather_relation,
            "import_data": {"enabled": bool(import_data),
                            "folder": import_tdump_dir,
                            "matched": len(rows_by_traj),
                            "missing": (import_missing_count if import_data else len(fails)),
                            "inferred_points": expected,
                            "inferred_run_hours": effective_run_hours,
                            "performance": import_performance},
            "n_saved": len(saved), "n_short": short, "expected_len": expected,
            "tdump_archive": archive_result,
            "storage_cleanup": {"files": cluster_cleanup_count,
                                "mb": round(cluster_cleanup_bytes / (1024 ** 2), 2)},
            "cluster_map": ("data:image/png;base64," + base64.b64encode(cmap_png).decode())
                           if cmap_png else None,
            "cluster_maps": cluster_maps,
            "elbow": ("data:image/png;base64," + base64.b64encode(elbow_png).decode())
                     if elbow_png else None,
            "timeline": ("data:image/png;base64," + base64.b64encode(tl_png).decode())
                        if tl_png else None}


# ============================ SERVER ============================
class Handler(BaseHTTPRequestHandler):
    _HEAVY_RAM_ROUTES = {
        "/api/cluster", "/api/cluster_ensemble", "/api/cluster_dispersion_run_missing",
        "/api/dispersion", "/api/dose_pipeline", "/api/ensemble_dispersion",
        "/api/ensemble_trajectory", "/api/eulerian", "/api/full_sim",
        "/api/geostat", "/api/geostat_preparedness", "/api/geostat_seasonal",
        "/api/ml_trajectory_predict", "/api/ml_trajectory_compare", "/api/multi_dispersion", "/api/risk",
        "/api/scs_persistence", "/api/trajectory", "/api/verify_domain",
    }

    def log_message(self, *a):
        pass

    def finish(self):
        """Run RAM compaction only after request locals and sockets are released."""
        try:
            super().finish()
        finally:
            if getattr(self, "_needs_ram_cleanup", False):
                compact_runtime_memory(getattr(self, "_ram_cleanup_reason",
                                               "heavy API response completed"))

    def _send(self, code, ctype, body, extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # API responses often contain multi-megabyte generated PNG/base64 data.
        # They are session results, not static assets, so browser disk caching
        # only duplicates data and rapidly inflates the PC cache.
        if self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)
        if self.path.startswith("/api/") and len(body) >= 2 * 1024 * 1024:
            self._needs_ram_cleanup = True
            self._ram_cleanup_reason = "large API payload sent"

    def _json(self, obj):
        payload = json.dumps(_json_safe(obj), separators=(",", ":")).encode("utf-8")
        route = urllib.parse.urlparse(self.path).path
        if route in self._HEAVY_RAM_ROUTES or len(payload) >= 512 * 1024:
            self._needs_ram_cleanup = True
            self._ram_cleanup_reason = route + " completed"
        accepts_gzip = "gzip" in self.headers.get("Accept-Encoding", "").lower()
        if accepts_gzip and len(payload) >= 65536:
            payload = gzip.compress(payload, compresslevel=4)
            self._send(200, "application/json", payload,
                       {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        else:
            self._send(200, "application/json", payload)

    def _locs(self, q):
        try:
            arr = json.loads(q.get("locs", ["[]"])[0])
        except Exception:
            arr = []
        out = []
        for i, l in enumerate(arr):
            try:
                out.append({"name": (l.get("name") or f"P{i+1}"),
                            "lat": float(l["lat"]), "lon": float(l["lon"]),
                            "elev": float(l.get("elev", 10) or 10)})
            except Exception:
                pass
        return out

    def _domain_overlays(self, g):
        overlay = {}
        if g("show_npp", "0") == "1":
            try:
                radius = max(10.0, min(float(g("npp_radius", "250")), 2500.0))
            except (TypeError, ValueError):
                radius = 250.0
            npps = []
            try:
                raw = json.loads(g("npps", "[]") or "[]")
                if not isinstance(raw, list):
                    raw = []
                for item in raw[:12]:
                    lat = float(item.get("lat")); lon = float(item.get("lon"))
                    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                        npps.append({"name": str(item.get("name") or "NPP")[:80],
                                     "lat": lat, "lon": lon, "radius_km": radius})
            except (TypeError, ValueError, json.JSONDecodeError, AttributeError):
                pass
            # Backward-compatible single-NPP query.
            if not npps:
                try:
                    lat = float(g("npp_lat")); lon = float(g("npp_lon"))
                    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                        npps.append({"name": (g("npp_name") or "NPP")[:80],
                                     "lat": lat, "lon": lon, "radius_km": radius})
                except (TypeError, ValueError):
                    pass
            if npps:
                overlay["npps"] = npps
        if g("show_receptor", "0") == "1":
            country = g("receptor") or "Malaysia"
            bbox = COUNTRY_BBOX.get(country)
            if bbox:
                overlay["receptor"] = {"country": country, "bbox": bbox,
                                       "capital": CAPITALS.get(country)}
        return overlay

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        g = lambda k, d=None: q.get(k, [d])[0]
        try:
            if u.path in ("/", "/index.html"):
                with open(HTML_FILE, "rb") as f:
                    self._send(200, "text/html; charset=utf-8", f.read(),
                               {"Cache-Control": "no-cache"})
            elif u.path == "/manifest.webmanifest":
                with open(MANIFEST_FILE, "rb") as f:
                    self._send(200, "application/manifest+json; charset=utf-8", f.read(),
                               {"Cache-Control": "public, max-age=3600"})
            elif u.path == "/mobile-sw.js":
                with open(SERVICE_WORKER_FILE, "rb") as f:
                    self._send(200, "application/javascript; charset=utf-8", f.read(),
                               {"Cache-Control": "no-cache",
                                "Service-Worker-Allowed": "/"})
            elif u.path in ("/app-icon-192.png", "/app-icon-512.png"):
                size = 512 if "512" in u.path else 192
                self._send(200, "image/png", pwa_icon_png(size),
                           {"Cache-Control": "public, max-age=86400"})
            elif u.path == "/api/available":
                self._json({"items": available_months(),
                            "map_vars": [{"key": k, "label": v["label"]} for k, v in MAP_CONFIG.items()],
                            "point_vars": [{"key": k, "label": v["label"], "kind": v["kind"]} for k, v in POINT_CONFIG.items()],
                            "geostat_vars": [{"key": k, "label": POINT_CONFIG[k]["label"] + (" [circular]" if k == "wdir" else "")} for k in GEOSTAT_VARS],
                            "cartopy": HAS_CARTOPY, "target": MALAYSIA_TARGET,
                            "met_sources": list(MET_SOURCES.keys()),
                            "radionuclides": list(RADIONUCLIDES.keys()),
                            "dose_factors": DOSE_FACTORS,
                            "dose_particles": dose_batch_particle_settings()})
            elif u.path == "/api/geostat_variables":
                try:
                    start_date = int(g("start")); days = max(1, int(g("days", "1")))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid start date and duration required."); return
                self._json(geostat_variable_availability(start_date, days))
            elif u.path == "/api/mobile_info":
                self._json({"host": self.headers.get("Host", ""),
                            "secure_context": self.headers.get("X-Forwarded-Proto", "http") == "https",
                            "pwa": True, "lan_only_recommended": True})
            elif u.path == "/api/era5_status":
                try:
                    yr = int(g("year")); mo = int(g("month"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"year & month required."); return
                self._json({"year": yr, "month": mo, "month_name": MONTHS[mo - 1],
                            "status": era5_status(yr, mo), "latest": era5_latest_available(),
                            "gdas_live": gdas_live_status(),
                            "arl_dir": MET_SOURCES["ERA5"]["dir"],
                            "grib2arl": os.path.exists(GRIB2ARL_EXE)})
            elif u.path == "/api/era5_download":
                try:
                    yr = int(g("year")); mo = int(g("month"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"year & month required."); return
                sets = [s for s in (g("sets", "2d,inv") or "").split(",") if s]
                days = None
                if g("days"):
                    try:
                        days = [f"{i:02d}" for i in range(1, int(g("days")) + 1)]
                    except ValueError:
                        days = None
                job = start_era5_job("download", yr, mo, sets=sets, days=days)
                self._json({"job": job["id"], "kind": "download"})
            elif u.path == "/api/era5_convert":
                try:
                    yr = int(g("year")); mo = int(g("month"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"year & month required."); return
                job = start_era5_job("convert", yr, mo)
                self._json({"job": job["id"], "kind": "convert"})
            elif u.path == "/api/era5_job":
                job = _ERA5_JOBS.get(g("id"))
                if not job:
                    self._send(404, "text/plain", b"job not found"); return
                self._json({"id": job["id"], "kind": job["kind"], "status": job["status"],
                            "log": job["log"], "done": job["done"], "ok": job["ok"],
                            "year": job["year"], "month": job["month"]})
            elif u.path == "/api/dates":
                path = find_2d(g("month"), g("year"))
                if not path:
                    self._json({"dates": []}); return
                with _LOCK:
                    ts = list_timestamps(path)
                self._json({"dates": [str(d) for d in sorted({d for d, t in ts})]})
            elif u.path == "/api/times":
                path = find_2d(g("month"), g("year"))
                sd = int(g("start")) if g("start") else None
                with _LOCK:
                    stamps = period_timestamps(path, sd, int(g("days", "1"))) if path else []
                self._json({"times": [stamp_label(d, t) for d, t in stamps]})
            elif u.path == "/api/map":
                png = render_map(g("month"), g("year"), g("var"), int(g("ts", "0")),
                                 int(g("start")) if g("start") else None, int(g("days", "1")))
                self._send(404, "text/plain", b"No data") if png is None else self._send(200, "image/png", png)
            elif u.path == "/api/plot":
                var = g("var"); locs = self._locs(q)
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                if var not in POINT_CONFIG or not locs:
                    self._send(400, "text/plain", b"Invalid variable/location"); return
                with _LOCK:
                    times, series, src, lev = extract_points_auto(
                        g("month"), g("year"), locs, var, sd, days)
                if not times:
                    msg = (f"No 3-D data for {var} in this period. Required monthly "
                           f"*3Dgrib.grib file(s) are missing or contain no matching profiles."
                           if var in (STABILITY_POINT_VARS | PROFILE_DERIVED_VARS) else "No data")
                    self._send(404, "text/plain", msg.encode("utf-8")); return
                png = render_windrose(times, series, locs) if POINT_CONFIG[var]["kind"] == "windrose" \
                    else render_lines(times, series, locs, var)
                self._send(200, "image/png", png)
            elif u.path == "/api/point_save":
                import csv
                var = g("var"); locs = self._locs(q)
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                if var not in POINT_CONFIG or not locs:
                    self._send(400, "text/plain", b"Invalid variable/location"); return
                with _LOCK:
                    times, series, source, level = extract_points_auto(
                        g("month"), g("year"), locs, var, sd, days)
                if not times:
                    self._send(404, "text/plain", b"No weather records available."); return
                os.makedirs(GEO_OUT, exist_ok=True)
                base = (f"point_weather_{var}_{g('month')}{g('year')}_"
                        f"{sd or 'all'}_{days}d_{datetime.datetime.now():%Y%m%d_%H%M%S}")
                csv_name = base + "_all_records.csv"
                with open(os.path.join(GEO_OUT, csv_name), "w", newline="",
                          encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    if POINT_CONFIG[var]["kind"] == "windrose":
                        writer.writerow(["timestamp_utc", "location", "latitude", "longitude",
                                         "elevation_m", "wind_speed", "wind_direction_deg",
                                         "source", "pressure_level"])
                        for location_index, location in enumerate(locs):
                            speed = np.asarray(series[location_index]["wspd"], dtype=float)
                            direction = np.asarray(series[location_index]["wdir"], dtype=float)
                            for index, timestamp in enumerate(times):
                                writer.writerow([timestamp, location["name"], location["lat"],
                                                 location["lon"], location.get("elev", 10),
                                                 speed[index] if index < len(speed) else "",
                                                 direction[index] if index < len(direction) else "",
                                                 source, level])
                    else:
                        cfg = POINT_CONFIG[var]
                        writer.writerow(["timestamp_utc", "location", "latitude", "longitude",
                                         "elevation_m", "variable", "unit", "value",
                                         "source", "pressure_level"])
                        for location_index, location in enumerate(locs):
                            values = np.asarray(series[location_index]["val"], dtype=float)
                            for index, timestamp in enumerate(times):
                                writer.writerow([timestamp, location["name"], location["lat"],
                                                 location["lon"], location.get("elev", 10),
                                                 cfg["label"], cfg["unit"],
                                                 values[index] if index < len(values) else "",
                                                 source, level])
                png_name = base + ".png"
                png = (render_windrose(times, series, locs)
                       if POINT_CONFIG[var]["kind"] == "windrose"
                       else render_lines(times, series, locs, var))
                with open(os.path.join(GEO_OUT, png_name), "wb") as fh:
                    fh.write(png)
                self._json({"saved": True, "folder": "geostat_output",
                            "csv": csv_name, "png": png_name, "records": len(times) * len(locs)})
            elif u.path == "/api/geostat":
                var = g("var"); locs = self._locs(q)
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                if var not in GEOSTAT_VARS or not locs:
                    self._send(400, "text/plain", b"Invalid variable/location"); return
                pack = compute_geostat(g("month"), g("year"), var, sd, days, locs)
                if pack is None:
                    msg = (f"No 3-D data for {var} in this period. Required monthly "
                           f"*3Dgrib.grib file(s) are missing or contain no matching profiles."
                           if var in (STABILITY_POINT_VARS | PROFILE_DERIVED_VARS) else "No data")
                    self._send(404, "text/plain", msg.encode("utf-8")); return
                monthly = geostat_monthly_analysis(pack, var)
                pack["monthly"] = monthly
                bounded_cache_put(
                    _GEO_CACHE, geostat_key(g("month"), g("year"), var, sd, days, locs),
                    pack, 3)
                png = geostat_fig(pack)
                confinement = pack.get("stability_pblh") or {}
                self._json({"result": pack["result"], "circular": pack.get("circular", False),
                            "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
                            "stability_pblh": ({
                                "rows": confinement.get("rows", []),
                                "thresholds": confinement.get("thresholds", {}),
                                "fig": ("data:image/png;base64," +
                                        base64.b64encode(confinement["png"]).decode())
                            } if confinement.get("png") else None),
                            "monthly": {"months": monthly.get("months", []),
                                        "single_month": monthly.get("single_month", False),
                                        "precipitation_totals": monthly.get("precipitation_totals", False),
                                        "rows": monthly.get("rows", []),
                                        "fig": ("data:image/png;base64," +
                                                base64.b64encode(monthly["png"]).decode()
                                                if monthly.get("png") else None)}})
            elif u.path == "/api/geostat_preparedness":
                locs = self._locs(q)
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                if not locs or sd is None:
                    self._send(400, "text/plain",
                               b"Valid period and at least one Section-2 NPP/location required."); return
                threshold_values = {}
                for query_name, key, default in [
                    ("vc", "low_vc_m2s", "6000"),
                    ("pblh", "shallow_pblh_m", "500"),
                    ("ri", "stable_ri", ".25"),
                    ("wet", "wet_mm", ".1")]:
                    try:
                        threshold_values[key] = float(g(query_name, default))
                    except (TypeError, ValueError):
                        threshold_values[key] = float(default)
                prep = atmospheric_preparedness_overview(
                    g("month"), g("year"), sd, days, locs,
                    receptor=(g("receptor") or "Malaysia"),
                    thresholds=threshold_values)
                self._json({"rows": prep["rows"],
                            "availability": prep["availability"],
                            "thresholds": prep["thresholds"],
                            "receptor": prep["receptor"],
                            "target_latlon": prep["target_latlon"],
                            "interpretation": prep["interpretation"],
                            "fig": ("data:image/png;base64," +
                                    base64.b64encode(prep["png"]).decode())})
            elif u.path == "/api/geostat_preparedness_save":
                prep = _GEO_PREP_CACHE.get("last")
                if not prep or not prep.get("rows"):
                    self._send(400, "text/plain",
                               b"Run Atmospheric Preparedness Overview first."); return
                os.makedirs(GEO_OUT, exist_ok=True)
                tag = re.sub(r"[^A-Za-z0-9_-]+", "_", prep.get("receptor", "receptor"))
                base = f"atmospheric_preparedness_{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                png_name = base + ".png"
                rows_name = base + "_metrics.csv"
                coverage_name = base + "_metric_coverage.csv"
                with open(os.path.join(GEO_OUT, png_name), "wb") as handle:
                    handle.write(prep["png"])
                write_dict_rows_csv(os.path.join(GEO_OUT, rows_name), prep["rows"])
                write_dict_rows_csv(os.path.join(GEO_OUT, coverage_name), prep["availability"])
                self._json({"saved": True, "folder": "geostat_output",
                            "files": [png_name, rows_name, coverage_name]})
            elif u.path == "/api/geostat_seasonal":
                var = g("var"); locs = self._locs(q)
                try:
                    seasons = json.loads(g("seasons") or "[]")
                except (TypeError, ValueError, json.JSONDecodeError):
                    self._send(400, "text/plain", b"Invalid seasonal date-range table."); return
                if var not in GEOSTAT_VARS or not locs:
                    self._send(400, "text/plain",
                               b"Invalid variable or no Section-2 location/NPP."); return
                result = compute_geostat_seasons(var, seasons, locs)
                if result.get("error"):
                    self._send(400, "text/plain",
                               str(result["error"]).encode("utf-8")); return
                self._json(result)
            elif u.path == "/api/geostat_seasonal_save":
                cached = _GEO_SEASON_CACHE.get("last")
                if not cached or not cached.get("items"):
                    self._send(400, "text/plain", b"Run Seasonal Analysis first."); return
                import csv
                os.makedirs(GEO_OUT, exist_ok=True)
                scope = (g("scope") or "summary").lower()
                save_csv = g("csv", "0") == "1"
                base = (f"seasonal_{cached['variable']}_"
                        f"{datetime.datetime.now():%Y%m%d_%H%M%S}")
                files = []
                comparison = cached.get("comparison") or {}
                rows = comparison.get("rows") or []
                if save_csv and scope != "all" and rows:
                    name = base + "_comparison.csv"
                    fields = []
                    for row in rows:
                        for key in row:
                            if key not in fields:
                                fields.append(key)
                    with open(os.path.join(GEO_OUT, name), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.DictWriter(fh, fieldnames=fields,
                                                extrasaction="ignore")
                        writer.writeheader(); writer.writerows(rows)
                    files.append(name)
                if comparison.get("png"):
                    name = base + "_comparison.png"
                    with open(os.path.join(GEO_OUT, name), "wb") as fh:
                        fh.write(comparison["png"])
                    files.append(name)
                for item in cached["items"]:
                    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", item["name"]).strip("_") or "season"
                    prefix = base + "_" + safe
                    if save_csv and scope != "all":
                        summary_name = prefix + "_summary.csv"
                        with open(os.path.join(GEO_OUT, summary_name), "w",
                                  encoding="utf-8") as fh:
                            fh.write("season,start_date,end_date,interpretation\n")
                            fh.write(",".join('"'+str(value).replace('"', '""')+'"' for value in
                                              [item["name"], item["start_date"], item["end_date"],
                                               item.get("interpretation", "")]) + "\n\n")
                            fh.write(geostat_csv(item["pack"]))
                        files.append(summary_name)
                    if save_csv and scope == "all":
                        full_name = prefix + "_all_weather_records.csv"
                        with open(os.path.join(GEO_OUT, full_name), "w",
                                  encoding="utf-8") as fh:
                            fh.write(geostat_full_csv(
                                item["pack"], item["name"], item["start_date"],
                                item["end_date"]))
                        files.append(full_name)
                    figure_name = prefix + ".png"
                    with open(os.path.join(GEO_OUT, figure_name), "wb") as fh:
                        fh.write(geostat_fig(item["pack"]))
                    files.append(figure_name)
                    confinement = item["pack"].get("stability_pblh") or {}
                    if confinement.get("png"):
                        confinement_png = prefix + "_stability_pblh.png"
                        with open(os.path.join(GEO_OUT, confinement_png), "wb") as fh:
                            fh.write(confinement["png"])
                        files.append(confinement_png)
                        if save_csv:
                            confinement_csv = (prefix + "_stability_pblh_" +
                                               ("full.csv" if scope == "all" else "summary.csv"))
                            with open(os.path.join(GEO_OUT, confinement_csv), "w",
                                      encoding="utf-8") as fh:
                                fh.write(stability_pblh_export_csv(
                                    confinement, full=(scope == "all")))
                            files.append(confinement_csv)
                    monthly = item["pack"].get("monthly") or {}
                    if monthly.get("png"):
                        monthly_name = prefix + "_monthly.png"
                        with open(os.path.join(GEO_OUT, monthly_name), "wb") as fh:
                            fh.write(monthly["png"])
                        files.append(monthly_name)
                self._json({"saved": True, "folder": "geostat_output",
                            "scope": scope, "files": files})
            elif u.path == "/api/siberian_high":
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                var = g("var") or "msl"
                pts_raw = g("points")
                if pts_raw:
                    points = json.loads(pts_raw)
                else:                            # backward-compatible default: SH + Equator
                    points = [{"name": "Siberian High", "lat": float(g("shlat", "50")),
                               "lon": float(g("shlon", "100"))},
                              {"name": "Equator", "lat": float(g("eqlat", "0")),
                               "lon": float(g("eqlon", "100"))}]
                self._json(multipoint_weather(
                    g("month"), g("year"), sd, days, var, points,
                    fig_title=g("figtitle"), x_label=g("xlabel"), y_label=g("ylabel")))
            elif u.path == "/api/siberian_high_save":
                last = _MPW_CACHE.get("last")
                if not last or not last.get("times"):
                    self._send(400, "text/plain", b"Run the comparison first."); return
                os.makedirs(GEO_OUT, exist_ok=True)
                base = f"multipoint_{last['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                files = []; png_name = base + ".png"
                with open(os.path.join(GEO_OUT, png_name), "wb") as fh:
                    fh.write(last["png"])
                files.append(png_name)
                if g("csv", "0") == "1":
                    scope = (g("scope") or "summary").lower()
                    csv_name = base + ("_full.csv" if scope == "full" else "_summary.csv")
                    if scope == "full":
                        rows = []
                        for location_index, location in enumerate(last["labels"]):
                            raw = last.get("raw_arrays", last["arrays"])[location_index]
                            filtered = last["arrays"][location_index]
                            for index, timestamp in enumerate(last["times"]):
                                raw_value = raw[index] if index < len(raw) else None
                                filtered_value = filtered[index] if index < len(filtered) else None
                                rows.append({"timestamp_utc": timestamp, "location": location,
                                             "variable": last["label"], "unit": last["unit"],
                                             "raw_value": raw_value,
                                             "filtered_value": filtered_value,
                                             "retained_after_outlier_filter": int(
                                                 filtered_value is not None and
                                                 np.isfinite(float(filtered_value)))})
                    else:
                        rows = []
                        for index, location in enumerate(last["labels"]):
                            values = np.asarray(last["arrays"][index], dtype=float)
                            valid = values[np.isfinite(values)]
                            rows.append({"location": location, "variable": last["label"],
                                         "unit": last["unit"], "n": int(valid.size),
                                         "mean": float(np.mean(valid)) if valid.size else None,
                                         "std": float(np.std(valid)) if valid.size else None,
                                         "median": float(np.median(valid)) if valid.size else None,
                                         "minimum": float(np.min(valid)) if valid.size else None,
                                         "maximum": float(np.max(valid)) if valid.size else None,
                                         "outliers_removed": last.get("outliers_by_location", [0] * len(last["labels"]))[index]})
                    write_dict_rows_csv(os.path.join(GEO_OUT, csv_name), rows); files.append(csv_name)
                self._json({"saved": True, "folder": "geostat_output", "files": files})
            elif u.path == "/api/scs_persistence":
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                box = (float(g("lat0", "3")), float(g("lat1", "18")),
                       float(g("lon0", "106")), float(g("lon1", "118")))
                self._json(scs_persistence_index(
                    g("month"), g("year"), sd, days, box=box,
                    corridor_name=g("corridor_name", "South China Sea"),
                    fig_title=g("figtitle"), x_label=g("xlabel"), y_label=g("ylabel")))
            elif u.path == "/api/scs_persistence_save":
                cached = _SCS_CACHE.get("last")
                if not cached:
                    self._send(400, "text/plain", b"Run Persistence Index first."); return
                os.makedirs(GEO_OUT, exist_ok=True)
                base = f"scs_persistence_{cached['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                files = []; png_name = base + "_seasonal.png"
                with open(os.path.join(GEO_OUT, png_name), "wb") as handle:
                    handle.write(cached["png"])
                files.append(png_name)
                if cached.get("time_png"):
                    time_name = base + "_timeseries.png"
                    with open(os.path.join(GEO_OUT, time_name), "wb") as handle:
                        handle.write(cached["time_png"])
                    files.append(time_name)
                if g("csv", "0") == "1":
                    scope = (g("scope") or "summary").lower()
                    rows = (cached["result"].get("timeline", []) if scope == "full"
                            else cached["result"].get("rows", []))
                    csv_name = base + ("_full.csv" if scope == "full" else "_summary.csv")
                    write_dict_rows_csv(os.path.join(GEO_OUT, csv_name), rows); files.append(csv_name)
                self._json({"saved": True, "folder": "geostat_output", "files": files})
            elif u.path == "/api/pressure_pi_correlation":
                try:
                    sd = int(g("start")) if g("start") else None
                    days = int(g("days", "1"))
                    box = (float(g("lat0", "3")), float(g("lat1", "18")),
                           float(g("lon0", "106")), float(g("lon1", "118")))
                    domains = json.loads(g("domains") or "[]")
                    self._json(pressure_pi_correlation(
                        g("month"), g("year"), sd, days, domains, corridor=box,
                        corridor_name=g("corridor_name", "South China Sea"),
                        fig_title=g("figtitle"), x_label=g("xlabel"), y_label=g("ylabel")))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    self._json({"error": f"Invalid pressure-domain request: {exc}"})
                except Exception as exc:
                    self._json({"error": f"Pressure–PI analysis failed: {exc}"})
            elif u.path == "/api/pressure_pi_save":
                cached = _PPI_CACHE.get("last")
                if not cached:
                    self._send(400, "text/plain", b"Run the MSLP-PI analysis first."); return
                os.makedirs(GEO_OUT, exist_ok=True)
                base = f"pressure_pi_{cached['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                files = []; png_name = base + ".png"
                with open(os.path.join(GEO_OUT, png_name), "wb") as handle:
                    handle.write(cached["png"])
                files.append(png_name)
                if g("csv", "0") == "1":
                    scope = (g("scope") or "summary").lower()
                    if scope == "full":
                        rows = cached.get("full_rows", [])
                    else:
                        rows = []
                        for row in cached["result"].get("correlations", []):
                            rows.append(dict({"analysis_group": "overall"}, **row))
                        for row in cached["result"].get("seasonal", []):
                            rows.append(dict({"analysis_group": "seasonal"}, **row))
                    csv_name = base + ("_full.csv" if scope == "full" else "_summary.csv")
                    write_dict_rows_csv(os.path.join(GEO_OUT, csv_name), rows); files.append(csv_name)
                self._json({"saved": True, "folder": "geostat_output", "files": files})
            elif u.path == "/api/rain_ratio":
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                box_a = (float(g("alat0", "0.5")), float(g("alat1", "7.5")),
                         float(g("alon0", "99.5")), float(g("alon1", "119.5")))
                box_b = (float(g("blat0", "2")), float(g("blat1", "21")),
                         float(g("blon0", "105")), float(g("blon1", "120")))
                self._json(rain_ratio_boxes(g("month"), g("year"), sd, days,
                        box_a=box_a, box_b=box_b,
                        name_a=g("namea", "Malaysia"), name_b=g("nameb", "SCS"),
                        fig_title=g("figtitle"), x_label=g("xlabel"), y_label=g("ylabel")))
            elif u.path == "/api/rain_ratio_save":
                cached = _RAIN_RATIO_CACHE.get("last")
                if not cached:
                    self._send(400, "text/plain", b"Run rainfall-ratio analysis first."); return
                os.makedirs(GEO_OUT, exist_ok=True)
                base = f"rain_ratio_{cached['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                files = []; seasonal_name = base + "_seasonal.png"
                with open(os.path.join(GEO_OUT, seasonal_name), "wb") as handle:
                    handle.write(cached["png"])
                files.append(seasonal_name)
                if cached.get("time_png"):
                    time_name = base + "_timeseries.png"
                    with open(os.path.join(GEO_OUT, time_name), "wb") as handle:
                        handle.write(cached["time_png"])
                    files.append(time_name)
                if g("csv", "0") == "1":
                    scope = (g("scope") or "summary").lower()
                    rows = (cached.get("full_rows", []) if scope == "full"
                            else cached["result"].get("rows", []))
                    csv_name = base + ("_full.csv" if scope == "full" else "_summary.csv")
                    write_dict_rows_csv(os.path.join(GEO_OUT, csv_name), rows); files.append(csv_name)
                self._json({"saved": True, "folder": "geostat_output", "files": files})
            elif u.path == "/api/ml_trajectory_models":
                era5_months = [{"year": item["year"],
                                "month": MONTHS.index(item["month"]) + 1,
                                "month_name": item["month"],
                                "value": f"{item['year']:04d}-{MONTHS.index(item['month']) + 1:02d}",
                                "label": f"{item['month']} {item['year']}"}
                               for item in available_months()]
                self._json({"ok": True, "models": available_ml_path_models(),
                            "weather_fields": list(ML_PATH_WEATHER_FIELDS),
                            "era5_months": era5_months})
            elif u.path == "/api/ml_era5_timestamps":
                self._json({"ok": True,
                            "timestamps": ml_era5_available_timestamps(
                                int(g("year")), int(g("month")))})
            elif u.path == "/api/ml_era5_weather":
                self._json(read_ml_era5_weather(g("model", ""), g("stamp", "")))
            elif u.path == "/api/ml_trajectory_predict":
                weather = {name: g(name) for name in ML_PATH_WEATHER_FIELDS}
                prediction = predict_ml_path_dashboard(
                    g("model", ""), g("launch", ""), weather, g("weather_mode", "manual"))
                if g("compare_hysplit", "0") == "1":
                    if not _CLUSTER_RUN_LOCK.acquire(blocking=False):
                        prediction["comparison"] = {
                            "ok": False,
                            "error": "Another trajectory/clustering HYSPLIT job is active. "
                                     "Wait for it to finish, then run this comparison again."}
                    else:
                        try:
                            prediction = add_ml_hysplit_comparison(prediction)
                        finally:
                            _CLUSTER_RUN_LOCK.release()
                self._json(prediction)
            elif u.path == "/api/ml_trajectory_compare":
                self._json(compare_ml_dashboard_prediction(g("prediction", ""), g("met", "ERA5")))
            elif u.path == "/api/ml_trajectory_progress":
                self._json(job_progress_snapshot(_ML_TRAJECTORY_PROGRESS, g("id", ""),
                                                 "Preparing HYSPLIT comparison..."))
            elif u.path == "/api/verify_domain":
                self._json(verify_domain_ogimet(
                        max_stations=int(g("maxst", "10")),
                        cover_deg=float(g("coverdeg", "1.0")),
                        sleep_s=float(g("sleep", "2.0"))))
            elif u.path == "/api/verify_domain_save":
                vr = _DISP_CACHE.get("verify")
                if not vr or not vr.get("rows"):
                    self._send(400, "text/plain", b"Run domain verification first."); return
                os.makedirs(DISP_OUT, exist_ok=True)
                base = f"verify_{vr['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(DISP_OUT, base + ".csv"), "w", encoding="utf-8") as fh:
                    fh.write("code,station,lat,lon,dist_deg,obs_days,matched_days,"
                             "wdir_MAE_deg,wdir_RMSE_deg,wspd_RMSE_ms,temp_RMSE_C\n")
                    for s in vr["rows"]:
                        fh.write(",".join(str(x) for x in [s["code"], s["name"], s["lat"], s["lon"],
                                 s.get("dist_deg"), s.get("n_days"), s.get("n_match"),
                                 s.get("wdir_mae"), s.get("wdir_rmse"),
                                 s.get("wspd_rmse"), s.get("temp_rmse")]) + "\n")
                self._json({"saved": True, "folder": "dispersion_output", "csv": base + ".csv"})
            elif u.path == "/api/geostat_save":
                var = g("var"); locs = self._locs(q)
                sd = int(g("start")) if g("start") else None
                days = int(g("days", "1"))
                key = geostat_key(g("month"), g("year"), var, sd, days, locs)
                pack = bounded_cache_get(_GEO_CACHE, key) or compute_geostat(
                    g("month"), g("year"), var, sd, days, locs)
                if pack is None:
                    self._send(404, "text/plain", b"No data"); return
                os.makedirs(GEO_OUT, exist_ok=True)
                base = f"geostat_{var}_{g('month')}{g('year')}_{sd or 'all'}_{days}d_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                files = []; save_csv = g("csv", "0") == "1"
                with open(os.path.join(GEO_OUT, base + ".png"), "wb") as f:
                    f.write(geostat_fig(pack))
                files.append(base + ".png")
                summary_csv = None
                if save_csv and (g("scope") or "summary").lower() != "all":
                    summary_csv = base + "_summary.csv"
                    with open(os.path.join(GEO_OUT, summary_csv), "w", encoding="utf-8") as f:
                        f.write(geostat_csv(pack))
                    files.append(summary_csv)
                full_csv = None
                if save_csv and (g("scope") or "summary").lower() == "all":
                    full_csv = base + "_all_weather_records.csv"
                    with open(os.path.join(GEO_OUT, full_csv), "w", encoding="utf-8") as f:
                        f.write(geostat_full_csv(pack))
                    files.append(full_csv)
                monthly = pack.get("monthly") or geostat_monthly_analysis(pack, var)
                monthly_csv = None; monthly_png = None
                if save_csv and (g("scope") or "summary").lower() != "all" and monthly.get("rows"):
                    import csv
                    monthly_csv = base + "_monthly_by_location.csv"
                    keys = ["month", "location", "n", "mean", "median", "std",
                            "minimum", "maximum", "total"]
                    with open(os.path.join(GEO_OUT, monthly_csv), "w", newline="",
                              encoding="utf-8") as f:
                        writer = csv.writer(f); writer.writerow(keys)
                        for row in monthly["rows"]:
                            writer.writerow([row.get(key) for key in keys])
                    files.append(monthly_csv)
                if monthly.get("png"):
                    monthly_png = base + "_monthly_by_location.png"
                    with open(os.path.join(GEO_OUT, monthly_png), "wb") as f:
                        f.write(monthly["png"])
                    files.append(monthly_png)
                confinement_csv = None; confinement_png = None
                confinement = pack.get("stability_pblh") or {}
                if confinement.get("png"):
                    confinement_png = base + "_stability_pblh.png"
                    with open(os.path.join(GEO_OUT, confinement_png), "wb") as f:
                        f.write(confinement["png"])
                    files.append(confinement_png)
                    if save_csv:
                        confinement_csv = (base + "_stability_pblh_" +
                                           ("full.csv" if (g("scope") or "summary").lower() == "all"
                                            else "summary.csv"))
                        with open(os.path.join(GEO_OUT, confinement_csv), "w",
                                  encoding="utf-8") as f:
                            f.write(stability_pblh_export_csv(
                                confinement,
                                full=(g("scope") or "summary").lower() == "all"))
                        files.append(confinement_csv)
                self._json({"saved": True, "folder": "geostat_output",
                            "csv": summary_csv, "png": base + ".png", "files": files,
                            "full_csv": full_csv,
                            "monthly_csv": monthly_csv, "monthly_png": monthly_png,
                            "stability_pblh_csv": confinement_csv,
                            "stability_pblh_png": confinement_png})
            elif u.path == "/api/ensemble_trajectory":
                locs = self._locs(q)
                if not locs:
                    self._send(400, "text/plain", b"At least one Section-2 location required."); return
                try:
                    start_dt = datetime.datetime.strptime(g("start"), "%Y%m%d")
                    start_dt = start_dt.replace(hour=int(g("hour", "0")))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid start date/hour required."); return
                self._json(run_trajectory_ensemble(
                    MONTHS[start_dt.month - 1], start_dt.year, start_dt.day,
                    start_dt.hour, locs, int(g("runhours", "120")),
                    g("receptor") or None))
            elif u.path == "/api/ensemble_dispersion":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                self._json(run_dispersion_ensemble(
                    lat, lon, g("name") or "NPP", g("country") or "Malaysia",
                    g("start", "20230122"), int(g("hour", "0")),
                    int(g("runhours", "120")), height=float(g("height", "20")),
                    grid_res=float(g("gridres", ".10")),
                    grid_span=float(g("gridspan", "60")),
                    out_every=int(g("outevery", "3")),
                    nuclides=(json.loads(g("nuclides")) if g("nuclides") else None),
                    numpar=int(g("numpar", "2500")),
                    maxpar=int(g("maxpar", "500000")),
                    other_approaches=(g("other", "0") in ("1", "true", "yes", "on")),
                    half_life_h=float(g("halflife", "192")),
                    K=float(g("kdiff", "5000")),
                    v_dep=float(g("vdep", "0.005"))))
            elif u.path == "/api/trajectory":
                locs = self._locs(q)
                if not locs:
                    self._send(400, "text/plain", b"At least one location required (Section 2)."); return
                sd = g("start"); dd = int(sd[6:8]) if sd and len(sd) >= 8 else 1
                res = run_trajectory(g("month"), int(g("year")), dd,
                                     int(g("hour", "0")), locs,
                                     int(g("runhours", "120")), g("receptor"),
                                     g("source") or "ERA5")
                self._json(res)
            elif u.path == "/api/trajectory_save":
                last = _TRAJ_CACHE.get("last")
                if not last:
                    self._send(400, "text/plain", b"Generate a trajectory first."); return
                os.makedirs(TRAJ_OUT, exist_ok=True)
                base = f"trajectory_{last['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(TRAJ_OUT, base + "_clean.csv"), "w", encoding="utf-8") as f:
                    f.write(TRAJ.clean_to_csv(last["rows"]))
                with open(os.path.join(TRAJ_OUT, base + "_topview.png"), "wb") as f:
                    f.write(TRAJ.plot_topview(last["rows"], base_dir=BASE_DIR,
                            labels=last["labels"], receptor=last.get("receptor_box")))
                with open(os.path.join(TRAJ_OUT, base + "_sideview.png"), "wb") as f:
                    f.write(TRAJ.plot_sideview(last["rows"], labels=last["labels"]))
                self._json({"saved": True, "folder": "trajectory_output",
                            "csv": base + "_clean.csv", "top": base + "_topview.png",
                            "side": base + "_sideview.png"})
            elif u.path == "/api/traj_weather":
                var = g("var")
                if var not in POINT_CONFIG:
                    self._send(400, "text/plain", b"Invalid variable"); return
                self._json(extract_traj_weather(var))
            elif u.path == "/api/traj_weather_save":
                wx = _TRAJ_CACHE.get("weather")
                if not wx:
                    self._send(400, "text/plain", b"Extract trajectory weather first."); return
                os.makedirs(TRAJ_OUT, exist_ok=True)
                base = f"trajweather_{wx['var']}_{wx['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(TRAJ_OUT, base + ".csv"), "w", encoding="utf-8") as f:
                    f.write(TRAJ.traj_weather_csv(wx["rbt"], wx["var"]))
                png = TRAJ.plot_traj_weather(wx["rbt"], wx["label"], wx["unit"],
                                             labels=wx["labels"], base_dir=BASE_DIR,
                                             circular=wx["circular"])
                with open(os.path.join(TRAJ_OUT, base + ".png"), "wb") as f:
                    f.write(png)
                self._json({"saved": True, "folder": "trajectory_output",
                            "csv": base + ".csv", "png": base + ".png"})
            elif u.path == "/api/stations":
                st = load_stations()
                countries = sorted({x["country"] for x in st if x["country"]})
                self._json({"stations": st, "countries": countries})
            elif u.path == "/api/cluster_archives":
                self._json(list_trajectory_txt_archives())
            elif u.path == "/api/cluster_progress":
                progress_id = str(g("id") or "")
                snapshot = job_progress_snapshot(
                    _CLUSTER_PROGRESS, progress_id, "Waiting for clustering to start.")
                self._json({"ok": True, **snapshot})
            elif u.path == "/api/multi_dispersion_archives":
                self._json(list_multi_dispersion_txt_archives())
            elif u.path == "/api/erms_layouts":
                self._json(list_stored_erms_layouts())
            elif u.path == "/api/erms_layout_save":
                result = store_cached_erms_layout(g("name"), g("source") or "consensus")
                if result.get("error"):
                    self._send(400, "text/plain", result["error"].encode("utf-8")); return
                self._json(result)
            elif u.path == "/api/multi_dispersion_traj_check":
                try:
                    folders = json.loads(g("folders") or "[]")
                    if not isinstance(folders, list):
                        raise ValueError("folders must be a list")
                    result = check_multi_dispersion_with_trajectories(
                        folders, g("start"), g("end"), int(g("every", "24")),
                        g("country") or "Malaysia", buffer_km=100.0,
                        angle_buffer_deg=20.0)
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    result = {"error": f"Invalid trajectory-check settings: {exc}"}
                self._json(result)
            elif u.path == "/api/dispersion_reach_setting":
                raw = g("activity_min")
                if raw not in (None, ""):
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        self._send(400, "text/plain", b"Activity threshold must be numeric."); return
                    if not math.isfinite(value) or value < 0:
                        self._send(400, "text/plain", b"Activity threshold must be finite and >= 0."); return
                    changed = value != float(_DISPERSION_REACH.get("activity_min", 0.0))
                    _DISPERSION_REACH["activity_min"] = value
                    if changed:
                        # Results from different reach definitions must never be
                        # pooled in the combined-source ERMS optimisation.
                        _MULTI_SOURCE_RISK.clear()
                self._json({"ok": True, **dispersion_reach_setting()})
            elif u.path == "/api/receptors":
                self._json({"receptors": [{"name": k, "bbox": v}
                            for k, v in COUNTRY_BBOX.items()]})
            elif u.path == "/api/cluster_ensemble":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                    elev = float(g("elev", "10"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                with _LOCK:
                    result = cluster_ensemble_run(
                        lat, lon, elev, g("name") or "NPP", g("start"), g("end"),
                        int(g("every", "6")), int(g("runhours", "72")),
                        max_runs=int(g("maxruns", "0")),
                        timeout=int(g("timeout", "600")))
                self._json(result)
            elif u.path == "/api/cluster":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                    elev = float(g("elev", "10"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                cluster_progress_id = str(g("progressid") or "")
                if not _CLUSTER_RUN_LOCK.acquire(blocking=False):
                    update_cluster_progress(cluster_progress_id, "error",
                        "Another trajectory import/weather job is active.",
                        status="error", done=True)
                    self._json({"error": "Another trajectory import/weather job is active. "
                                         "Wait for it to finish before starting a new run."}); return
                try:
                    res = cluster_run(lat, lon, elev, g("start"), g("end"),
                                      int(g("every", "6")), int(g("runhours", "72")),
                                      g("source") or "ERA5",
                                      receptor_country=g("country") or "Malaysia",
                                      relate_weather=(g("relweather", "0") == "1"),
                                      cluster_method=g("method") or "hysplit",
                                      cluster_kmax=int(g("kmax", "8")),
                                      cluster_final_k=int(g("finalk", "0")),
                                      source_name=g("name") or "NPP",
                                      archive_tdump=(g("archivetdump", "0") == "1"),
                                      archive_cluster_info=(g("archiveclusterinfo", "0") == "1"),
                                       import_data=(g("importdata", "0") == "1"),
                                       import_folder=g("importfolder"),
                                       perform_clustering=(g("docluster", "1") == "1"),
                                       progress_id=cluster_progress_id)
                finally:
                    _CLUSTER_RUN_LOCK.release()
                self._json(res)
            elif u.path == "/api/cluster_save":
                last = _CLUSTER_CACHE.get("last")
                if not last:
                    self._send(400, "text/plain", b"Run clustering first."); return
                os.makedirs(CLUSTER_OUT, exist_ok=True)
                base = f"cluster_{last['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(CLUSTER_OUT, base + ".csv"), "w", encoding="utf-8") as f:
                    f.write(TC.clusters_to_csv(last["result"]))
                with open(os.path.join(CLUSTER_OUT, base + "_clusters.png"), "wb") as f:
                    f.write(TC.plot_clusters(last["rows_by_traj"], last["result"], base_dir=BASE_DIR))
                cluster_slide_files = []
                for cluster in last["result"].get("clusters", []):
                    cid = int(cluster["cluster"])
                    filename = base + f"_cluster_{cid}.png"
                    with open(os.path.join(CLUSTER_OUT, filename), "wb") as f:
                        f.write(TC.plot_clusters(
                            last["rows_by_traj"], last["result"], base_dir=BASE_DIR,
                            focus_cluster=cid))
                    cluster_slide_files.append(filename)
                with open(os.path.join(CLUSTER_OUT, base + "_elbow.png"), "wb") as f:
                    f.write(TC.plot_elbow(last["result"]))
                with open(os.path.join(CLUSTER_OUT, base + "_timeline.png"), "wb") as f:
                    f.write(TC.plot_timeline(last["result"]["labels"],
                            last.get("starts", {}), last["result"]["best_k"]))
                corr_csv = None; records_csv = None; iterative_outcomes_csv = None
                corr = last.get("corr") or {}
                if corr.get("ok") and corr.get("table"):
                    import csv
                    corr_csv = base + "_weather_correlation.csv"
                    with open(os.path.join(CLUSTER_OUT, corr_csv), "w", newline="",
                              encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["weather_predictor", "trajectory_outcome", "pearson_r",
                                    "pearson_ci_low", "pearson_ci_high", "pearson_p",
                                    "pearson_p_display", "pearson_q_fdr", "pearson_q_display",
                                    "spearman_rho", "spearman_p", "spearman_p_display",
                                    "spearman_q_fdr", "spearman_q_display", "spearman_p_method",
                                    "n", "effect_magnitude", "evidence", "closely_related"])
                        for row in corr["table"]:
                            w.writerow([row["pred"], row["out"], row["r"],
                                        row.get("ci_low"), row.get("ci_high"), row["p"],
                                        row.get("p_text"), row.get("q_fdr"), row.get("q_text"),
                                        row["rho"], row.get("rho_p"), row.get("rho_p_text"),
                                        row.get("rho_q_fdr"), row.get("rho_q_text"),
                                        row.get("rho_p_method"), row["n"],
                                        row.get("effect_magnitude"), row.get("evidence"),
                                        row.get("closely_related")])
                if last.get("corr_records"):
                    import csv
                    records_csv = base + "_weather_trajectory_records.csv"
                    keys = ["trajectory", "start_utc", "cluster", "speed", "wind_align",
                            "temp_c", "blh", "ustar", "precip", "stability_ri",
                            "lapse_rate", "net_distance_km", "path_length_km",
                            "mean_height_m", "max_height_m", "endpoint_receptor_km",
                            "receptor_alignment"]
                    with open(os.path.join(CLUSTER_OUT, records_csv), "w", newline="",
                              encoding="utf-8") as f:
                        w = csv.writer(f); w.writerow(keys)
                        for row in last["corr_records"]:
                            w.writerow([row.get(k) for k in keys])
                relation_name = base + "_iterative_outcomes.csv"
                if save_iterative_outcomes_csv(
                        os.path.join(CLUSTER_OUT, relation_name),
                        last.get("weather_relation")):
                    iterative_outcomes_csv = relation_name
                self._json({"saved": True, "folder": "cluster_output",
                            "csv": base + ".csv", "clusters": base + "_clusters.png",
                            "cluster_slides": cluster_slide_files,
                            "elbow": base + "_elbow.png", "timeline": base + "_timeline.png",
                            "corr_csv": corr_csv, "records_csv": records_csv,
                            "iterative_outcomes_csv": iterative_outcomes_csv})
            elif u.path == "/api/times2":
                import datetime as _dt
                _var = g("var") or "t2m"
                _start = g("start"); _days = int(g("days", "3"))
                _needs_3d = _var in ("stability", "bulk_ri")
                stamps = enumerate_map_times(_start, int(g("hour", "0")), _days,
                                             "3d" if _needs_3d else "2d")
                payload = {"times": [stamp_label(d, t) for d, t in stamps]}
                if _needs_3d:
                    missing = []
                    try:
                        _sdt = _dt.datetime.strptime(str(_start), "%Y%m%d")
                        _edt = _sdt + _dt.timedelta(days=max(_days, 1) - 1)
                        _cur = _dt.date(_sdt.year, _sdt.month, 1)
                        _last = _dt.date(_edt.year, _edt.month, 1)
                        while _cur <= _last:
                            _fn = f"{MONTHS[_cur.month - 1]}{_cur.year}3Dgrib.grib"
                            if not find_3d(MONTHS[_cur.month - 1], _cur.year):
                                missing.append(_fn)
                            _cur = _dt.date(_cur.year + (_cur.month == 12),
                                            (_cur.month % 12) + 1, 1)
                    except (TypeError, ValueError):
                        pass
                    payload.update({"requires_3d": True, "missing_3d_files": missing,
                                    "data_3d_available": bool(stamps)})
                self._json(payload)
            elif u.path == "/api/map2":
                _var = g("var") or "t2m"
                _needs_3d = _var in ("stability", "bulk_ri")
                stamps = enumerate_map_times(g("start"), int(g("hour", "0")),
                                             int(g("days", "3")),
                                             "3d" if _needs_3d else "2d")
                if not stamps:
                    self._send(404, "text/plain", b"No data for this period"); return
                ts = max(0, min(int(g("ts", "0")), len(stamps) - 1))
                d, t = stamps[ts]
                if _var not in MAP_CONFIG:
                    self._send(400, "text/plain", b"Unknown map variable"); return
                if _needs_3d:
                    _yr = int(d) // 10000; _mo = (int(d) // 100) % 100
                    _expected = f"{MONTHS[_mo - 1]}{_yr}3Dgrib.grib"
                    if not find_3d(MONTHS[_mo - 1], _yr):
                        self._send(404, "text/plain",
                                   ("ERA5 3-D data is not available for this vertical-diagnostic map. "
                                    f"Missing file: {_expected}").encode()); return
                png = render_map_at(_var, d, t, overlays=self._domain_overlays(g))
                if png is None:
                    _required = ("temperature/geopotential"
                                 if _var == "stability" else
                                 "temperature/geopotential/u-wind/v-wind")
                    msg = ((f"ERA5 3-D file exists, but the required {_required} pressure-level "
                            f"fields are unavailable at {stamp_label(d, t)} UTC.")
                           if _needs_3d else "No data for this map/time.")
                    self._send(422, "text/plain", msg.encode())
                else:
                    self._send(200, "image/png", png)
            elif u.path == "/api/map_tiles":
                _var = g("var") or "t2m"
                if _var not in MAP_CONFIG:
                    self._send(400, "text/plain", b"Unknown map variable"); return
                _stamps = []
                for token in str(g("stamps", "") or "").split(","):
                    token = token.strip()
                    if len(token) != 10 or not token.isdigit():
                        continue
                    try:
                        _when = datetime.datetime.strptime(token, "%Y%m%d%H")
                    except ValueError:
                        continue
                    _stamps.append((int(_when.strftime("%Y%m%d")), _when.hour * 100))
                    if len(_stamps) >= 12:
                        break
                if not _stamps:
                    self._send(400, "text/plain", b"Select at least one valid date/time"); return
                try:
                    _cols = max(1, min(int(g("cols", "2")), 4))
                except ValueError:
                    _cols = 2
                png = render_map_tiles(_var, _stamps, _cols,
                                       overlays=self._domain_overlays(g))
                if png is None:
                    self._send(404, "text/plain", b"No data for the selected map dates")
                else:
                    self._send(200, "image/png", png)
            elif u.path == "/api/cluster_reset":
                last = _CLUSTER_CACHE.get("last")
                deleted = 0
                paths = list(last.get("tdumps", [])) if last else []
                for pth in paths:
                    try:
                        if os.path.exists(pth):
                            os.remove(pth); deleted += 1
                    except Exception:
                        pass
                if last:
                    last["tdumps"] = []
                self._json({"reset": True, "deleted": deleted})
            elif u.path == "/api/cluster_map":
                last = _CLUSTER_CACHE.get("last")
                if not last or not last.get("rows_by_traj"):
                    self._send(400, "text/plain", b"Run clustering first."); return
                try:
                    cid = int(g("cluster"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid cluster number required."); return
                valid = {int(c["cluster"]) for c in last["result"].get("clusters", [])}
                if cid not in valid:
                    self._send(404, "text/plain", b"Cluster not found."); return
                png = TC.plot_clusters(last["rows_by_traj"], last["result"],
                                       base_dir=BASE_DIR, focus_cluster=cid)
                self._send(200, "image/png", png)
            elif u.path == "/api/cluster_relevancy":
                last = _CLUSTER_CACHE.get("last")
                if not last or not last.get("rows_by_traj"):
                    self._send(400, "text/plain", b"Run clustering first."); return
                country = g("country")
                if country not in CAPITALS:
                    self._send(400, "text/plain", b"Unknown country."); return
                clat, clon = CAPITALS[country]
                src = last.get("src")
                if not src:
                    launches = []
                    for seq in last["rows_by_traj"].values():
                        if seq:
                            row = min(seq, key=lambda value: abs(float(value.get("age_h", 0.0))))
                            launches.append((float(row["latitude"]), float(row["longitude"])))
                    src = ((float(np.median([p[0] for p in launches])),
                            float(np.median([p[1] for p in launches]))) if launches
                           else (clat, clon))
                bbox = COUNTRY_BBOX.get(country)
                raw_sector = _focus_receptor_sector(src[0], src[1], bbox)
                if raw_sector:
                    centre = float(raw_sector["centre"])
                    width = min(360.0, 2.0 * float(raw_sector["half_width"]))
                else:
                    centre = float(RD.bearing_deg(src[0], src[1], clat, clon))
                    width = 90.0
                receptor_sector = {
                    "center_deg": centre, "width_deg": width,
                    "start_deg": (centre - width / 2.0) % 360.0,
                    "end_deg": (centre + width / 2.0) % 360.0,
                    "source": "receptor-country bounding-box perimeter from trajectory source"}
                rel = TC.country_relevancy(
                    last["rows_by_traj"], last.get("starts", {}), clat, clon,
                    receptor_sector=receptor_sector, angular_buffer_deg=10.0,
                    receptor_bbox=bbox, distance_buffer_km=100.0)
                png = TC.plot_relevancy(rel["per"], last.get("starts", {}), country)
                wr = TC.plot_relevancy_windrose(rel["per"], country)
                geomap = TC.plot_relevancy_geomap(
                    last["rows_by_traj"], rel["per"], country, rel["sector"],
                    receptor_bbox=bbox, base_dir=BASE_DIR,
                    location=last.get("location") or "trajectory source")
                _CLUSTER_CACHE["relevancy"] = {
                    "country": country, "rel": rel, "geomap": geomap}
                self._json({"ok": True, "country": country, "capital": [clat, clon],
                            "location": last.get("location"),
                            "met_source": last.get("met_source"),
                            "receptor_sector": rel["sector"],
                            "relevancy": rel,
                            "fig": "data:image/png;base64," + base64.b64encode(png).decode(),
                            "windrose": "data:image/png;base64," + base64.b64encode(wr).decode(),
                            "geomap": "data:image/png;base64," + base64.b64encode(geomap).decode()})
            elif u.path == "/api/cluster_dispersion_check":
                self._json(check_cluster_relevant_dispersion(g("met")))
            elif u.path == "/api/cluster_dispersion_run_missing":
                try:
                    stamps = json.loads(g("stamps") or "[]")
                    settings = json.loads(g("settings") or "{}")
                    if not isinstance(stamps, list) or not isinstance(settings, dict):
                        raise ValueError("stamps/settings have invalid types")
                    result = run_cluster_missing_relevant_dispersion(
                        g("met"), stamps, settings, progress_id=str(g("progressid") or ""))
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    result = {"error": f"Invalid missing-dispersion request: {exc}"}
                self._json(result)
            elif u.path == "/api/dispersion_frame":
                last = _DISP_CACHE.get("last")
                if not last:
                    self._send(400, "text/plain", b"Run a HYSPLIT dispersion first."); return
                frames = last["frames"]
                ts = max(0, min(int(g("ts", "0")), len(frames) - 1))
                field = g("field") or last["fields"][0]
                fr = frames[ts]
                vals = fr["data"].get(field)
                if vals is None:
                    self._send(404, "text/plain", b"Unknown field"); return
                png = RD.plot_dose_frame(fr["lat"], fr["lon"], vals, last["src"], last["tgt"],
                                         field=field, time_label=last["labels"][ts],
                                         target_name=last["country"], extent=last["extent"])
                self._send(200, "image/png", png)
            elif u.path == "/api/dispersion_districts":
                last = _DISP_CACHE.get("last")
                if not last:
                    self._send(400, "text/plain", b"Run a HYSPLIT dispersion first."); return
                D = load_districts()
                if not D:
                    self._send(404, "text/plain",
                               b"Malaysia district shapefile not found in hysplit4/working/gadm41_MYS_shp."); return
                sp_default = (last["fields"][0][:4] if last["fields"] else "C137")
                species = g("species") or sp_default
                lats, lons, dep, conc, depf, concf = aggregate_species(
                    last["frames"], last["fields"], species)
                res = DIST.analyze(lats, lons, dep, conc, D)
                activity_min = float(dispersion_reach_setting()["activity_min"])
                if activity_min > 0:
                    res["rows"] = [row for row in res["rows"]
                                   if float((row.get("concentration") or {}).get("max") or 0.0)
                                   >= activity_min]
                res["n_affected"] = len(res["rows"])
                res["reach_activity_setting"] = dispersion_reach_setting()
                # merge per-district effective dose (con2rem): cumulative + avg rate
                dose_ok = False
                try:
                    dst = con2rem_district_stats(D)
                    if dst.get("ok"):
                        dose_ok = True
                        by_name = {}
                        for di, st_ in dst["stats"].items():
                            by_name[D[di]["name"]] = st_
                        for r in res["rows"]:
                            st_ = by_name.get(r["district"], {})
                            r["cum_dose"] = round(st_["cum"], 6) if st_.get("cum") is not None else None
                            r["avg_rate"] = round(st_["avg_rate"], 6) if st_.get("avg_rate") is not None else None
                        # sort so the highest cumulative dose is on top when dose available
                        res["rows"].sort(key=lambda r: -(r.get("cum_dose") or 0))
                except Exception as _dse:
                    print("district dose merge failed:", _dse)
                meta = load_district_metadata()
                frequencies = [0.0] * len(D); populations = [0.0] * len(D)
                maximum_doses = [0.0] * len(D); mean_doses = [0.0] * len(D)
                maximum_dep = [0.0] * len(D); maximum_conc = [0.0] * len(D)
                affected_indices = set()
                for di, district in enumerate(D):
                    key = " ".join(str(district["name"]).lower().split())
                    populations[di] = float((meta.get(key) or {}).get("population", 0.0))
                for row in res["rows"]:
                    di = int(row.get("di", -1))
                    row["zone"] = district_zone(row.get("district"))
                    if 0 <= di < len(D):
                        affected_indices.add(di); frequencies[di] = 1.0
                        maximum_doses[di] = float(row.get("cum_dose") or 0.0)
                        mean_doses[di] = float(row.get("cum_dose") or 0.0)
                        maximum_dep[di] = float((row.get("deposition") or {}).get("max") or 0.0)
                        maximum_conc[di] = float((row.get("concentration") or {}).get("max") or 0.0)
                zone_analysis = build_zone_assessment(
                    D, frequencies, populations, max_doses=maximum_doses,
                    mean_doses=mean_doses, max_deposition=maximum_dep,
                    max_concentration=maximum_conc,
                    scenario_reached=[affected_indices], frequency_denominator=1)
                zone_png = plot_zone_assessment(
                    zone_analysis, "Single-dispersion district impact by preset zone")
                aff = [r["district"] for r in res["rows"]]
                png = DIST.plot_district_map(D, lats, lons, dep, aff, last["src"], last["tgt"],
                                             species=(depf or species),
                                             target_name=last["country"])
                _DISP_CACHE["districts"] = {"rows": res["rows"], "species": species,
                                            "tag": last["name"],
                                            "zone_analysis": zone_analysis,
                                            "zone_png": zone_png}
                self._json({"ok": True, "species": species, "dep_field": depf,
                            "conc_fields": concf, "n_affected": res["n_affected"],
                            "dose_ok": dose_ok, "rows": res["rows"],
                            "zone_analysis": zone_analysis,
                            "zone_fig": ("data:image/png;base64," +
                                         base64.b64encode(zone_png).decode()
                                         if zone_png else None),
                            "fig": "data:image/png;base64," + base64.b64encode(png).decode()})
            elif u.path == "/api/dispersion_districts_save":
                dd = _DISP_CACHE.get("districts")
                if not dd:
                    self._send(400, "text/plain", b"Run the district analysis first."); return
                os.makedirs(DISP_OUT, exist_ok=True)
                base = f"districts_{dd['tag']}_{dd['species']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(DISP_OUT, base + ".csv"), "w", encoding="utf-8") as fh:
                    fh.write(DIST.to_csv(dd["rows"]))
                zone_csv = None; zone_png_name = None
                if dd.get("zone_analysis"):
                    import csv
                    zone_csv = base + "_zones.csv"
                    keys = list(dd["zone_analysis"][0].keys())
                    with open(os.path.join(DISP_OUT, zone_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(keys)
                        for row in dd["zone_analysis"]:
                            writer.writerow([row.get(key) for key in keys])
                if dd.get("zone_png"):
                    zone_png_name = base + "_zones.png"
                    with open(os.path.join(DISP_OUT, zone_png_name), "wb") as fh:
                        fh.write(dd["zone_png"])
                self._json({"saved": True, "folder": "dispersion_output",
                            "csv": base + ".csv", "zone_csv": zone_csv,
                            "zone_png": zone_png_name})
            elif u.path == "/api/npp_summary":
                self._json(npp_summary())
            elif u.path == "/api/npp_map":
                png = plot_npp_map()
                self._send(200, "image/png", png)
            elif u.path == "/api/npp_live":
                summ = npp_summary()
                live = fetch_pris_live()
                if live:
                    src = live["source"]; fetched = live.get("fetched")
                    op = live.get("operational", summ["counts"]["operational"])
                    con = live.get("construction", summ["counts"]["construction"])
                else:
                    src = "Local IAEA dataset (PRIS tak dapat dicapai)"; fetched = None
                    op = summ["counts"]["operational"]; con = summ["counts"]["construction"]
                self._json({"source": src, "fetched": fetched, "live": bool(live),
                            "operational": op, "construction": con,
                            "shutdown": summ["counts"]["shutdown"],
                            "local_counts": summ["counts"]})
            elif u.path == "/api/risk":
                country = g("country") or "Malaysia"
                tgt = CAPITALS.get(country, MALAYSIA_TARGET)
                mode = g("mode") or "auto"
                use_traj = (mode == "trajectory") or (mode == "auto" and len(_RISK_SOURCES) > 0)
                if use_traj and _RISK_SOURCES:
                    near_km = float(g("near", "500"))
                    bbox = COUNTRY_BBOX.get(country)
                    items = []
                    for key, S in _RISK_SOURCES.items():
                        rbt = S["rows_by_traj"]; N = max(len(rbt), 1)
                        per = receptor_reach(rbt, bbox)["per_traj"] if bbox else {}
                        reach_cnt = sum(1 for v in per.values() if v["reached"])
                        near_cnt = sum(1 for v in per.values()
                                       if v["nearest_km"] is not None and v["nearest_km"] <= near_km)
                        try:
                            raw_sector = _focus_receptor_sector(S["lat"], S["lon"], bbox)
                            receptor_sector = None
                            if raw_sector:
                                centre = float(raw_sector["centre"])
                                width = min(360.0, 2.0 * float(raw_sector["half_width"]))
                                receptor_sector = {"center_deg": centre, "width_deg": width,
                                                   "start_deg": (centre - width / 2.0) % 360.0,
                                                   "end_deg": (centre + width / 2.0) % 360.0}
                            rel = TC.country_relevancy(
                                rbt, S["starts"], tgt[0], tgt[1],
                                receptor_sector=receptor_sector,
                                angular_buffer_deg=10.0, receptor_bbox=bbox,
                                distance_buffer_km=100.0)
                            align = rel.get("pct_relevant", 0) / 100.0
                        except Exception:
                            align = 0.0
                        dist = RD.haversine_km(tgt[0], tgt[1], S["lat"], S["lon"])
                        items.append({"name": S["name"], "country": S["country"] or "-",
                                      "status": S["status"], "lat": round(S["lat"], 3),
                                      "lon": round(S["lon"], 3), "dist_km": round(dist, 1),
                                      "mw": S["mw"], "n_traj": N,
                                      "reach_frac": round(reach_cnt / N, 3),
                                      "near_frac": round(near_cnt / N, 3),
                                      "align_frac": round(align, 3)})
                    ranked = RD.trajectory_risk_scores(items)
                    png = RD.plot_risk_ranking(ranked, topn=15, receptor=country)
                    _RISK_CACHE["last"] = {"ranked": ranked, "country": country,
                                           "tag": f"traj_{country}", "mode": "trajectory"}
                    self._json({"ok": True, "mode": "trajectory", "country": country,
                                "n": len(ranked), "near_km": near_km, "ranked": ranked,
                                "fig": "data:image/png;base64," + base64.b64encode(png).decode()})
                else:
                    sd = g("start", "20220801"); days = int(g("days", "7"))
                    tol = float(g("tol", "45")); maxkm = float(g("maxkm", "4000"))
                    topn = int(g("scan", "25"))
                    cand = npp_candidates(tgt, max_km=maxkm)[:topn]
                    if not cand:
                        self._send(404, "text/plain", b"No NPPs in domain for this range"); return
                    mylist, si, ei = months_in_range(sd, days)
                    with _LOCK:
                        scr = screen_npps(mylist, si, ei, cand, tgt, tol_deg=tol)
                    ranked = RD.composite_scores([dict(x) for x in scr])
                    png = RD.plot_risk_ranking(ranked, topn=15, receptor=country)
                    _RISK_CACHE["last"] = {"ranked": ranked, "country": country,
                                           "tag": f"{sd}_{days}d", "mode": "screen"}
                    self._json({"ok": True, "mode": "screen", "country": country,
                                "n": len(ranked), "period": [si, ei], "ranked": ranked,
                                "fig": "data:image/png;base64," + base64.b64encode(png).decode()})
            elif u.path == "/api/risk_sources":
                self._json({"sources": [{"name": S["name"], "country": S["country"],
                                         "status": S["status"], "mw": S["mw"],
                                         "n_traj": S["n_traj"], "lat": round(S["lat"], 3),
                                         "lon": round(S["lon"], 3), "period": S["period"]}
                                        for S in _RISK_SOURCES.values()]})
            elif u.path == "/api/risk_reset":
                n = len(_RISK_SOURCES); _RISK_SOURCES.clear()
                self._json({"reset": True, "cleared": n})
            elif u.path == "/api/risk_save":
                last = _RISK_CACHE.get("last")
                if not last:
                    self._send(400, "text/plain", b"Run the risk ranking first."); return
                os.makedirs(RISK_OUT, exist_ok=True)
                base = f"risk_{last.get('mode','screen')}_{last['country']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                csv = RD.traj_risk_to_csv(last["ranked"]) if last.get("mode") == "trajectory" \
                    else RD.risk_to_csv(last["ranked"])
                with open(os.path.join(RISK_OUT, base + ".csv"), "w", encoding="utf-8") as fh:
                    fh.write(csv)
                with open(os.path.join(RISK_OUT, base + ".png"), "wb") as fh:
                    fh.write(RD.plot_risk_ranking(last["ranked"], topn=15, receptor=last["country"]))
                self._json({"saved": True, "folder": "risk_output",
                            "csv": base + ".csv", "png": base + ".png"})
            elif u.path == "/api/dispersion":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                name = g("name") or "NPP"; country = g("country") or "Malaysia"
                tgt = CAPITALS.get(country, MALAYSIA_TARGET)
                engine = g("engine") or "gaussian"
                if engine == "hysplit":
                    res = run_hysplit_dispersion(lat, lon, name, country, tgt,
                            g("start", "20230415"), int(g("hour", "0")),
                            int(g("runhours", "24")), g("metsrc") or "ERA5",
                            float(g("height", "20")),
                            grid_res=float(g("gridres", "0.10")),
                            grid_span=float(g("gridspan", "60")),
                            out_every=int(g("outevery", "3")),
                            nuclides=(json.loads(g("nuclides")) if g("nuclides") else None))
                    self._json(res); return
                if engine == "eulerian":
                    res = run_eulerian(lat, lon, name, country,
                            g("start", "20230415"), int(g("hour", "0")),
                            int(g("days", "5")), g("metsrc") or "ERA5",
                            half_life_h=float(g("halflife", "192")),
                            K=float(g("kdiff", "5000")), v_dep=float(g("vdep", "0.005")),
                            span_deg=float(g("gridspan")) if g("gridspan") else None)
                    if isinstance(res, dict) and res.get("ok"):
                        res["engine"] = "eulerian"
                        res["receptor_ratio"] = round((res.get("reach_pct") or 0.0) / 100.0, 5)
                    self._json(res); return
                sd = g("start", "20220801"); days = int(g("days", "7"))
                hl = float(g("halflife", "192"))
                mylist, si, ei = months_in_range(sd, days)
                wind_mode = str(g("gwindmode", "era5")).lower()
                if wind_mode == "manual":
                    wind_speed = max(float(g("gwindspeed", "3")), 0.0)
                    wind_from = math.radians(float(g("gwindfrom", "0")) % 360.0)
                    # Meteorological direction is where the wind comes FROM.
                    um = -wind_speed * math.sin(wind_from)
                    vm = -wind_speed * math.cos(wind_from)
                    spread = 0.0; nobs = 1
                else:
                    with _LOCK:
                        um, vm, spread, nobs = mean_wind_at(mylist, si, ei, lat, lon)
                    if nobs == 0:
                        self._send(404, "text/plain", b"No wind data for this source/period."); return
                span = float(g("gspan", "8"))
                LON, LAT, C, gaussian_meta = RD.hotspot_gaussian_grid(
                    lat, lon, um, vm,
                    material_at_risk_bq=float(g("gmar", "1e12")),
                    damage_ratio=float(g("gdr", "1")),
                    leakpath_factor=float(g("glpf", "1")),
                    airborne_fraction=float(g("garf", "1")),
                    respirable_fraction=float(g("grf", "1")),
                    release_duration_min=float(g("greleasemin", "10")),
                    effective_height_m=float(g("gheight", "20")),
                    receptor_height_m=float(g("greceptorheight", "1.5")),
                    wind_reference_height_m=float(g("gwindrefheight", "10")),
                    wind_profile_exponent=float(g("gwindexponent", "0.2")),
                    stability=g("gstability", "D"), terrain=g("gterrain", "standard"),
                    surface_roughness_cm=float(g("gz0", "3")),
                    sample_time_min=float(g("gsamplemin", "10")),
                    deposition_velocity_ms=float(g("gdepvel", "0.003")),
                    washout_coefficient_s=float(g("gwashout", "0")),
                    half_life_h=hl,
                    inversion_height_m=float(g("ginversion", "0")),
                    span_deg=span, n=int(g("ggridn", "301")),
                    max_distance_km=float(g("gmaxdistance", "200")))
                cmax = float(np.nanmax(C)) if np.isfinite(C).any() else 0.0
                ct = grid_receptor_activity(LON, LAT, C, country, tgt)
                reaches, ratio, reach_setting = dispersion_reach_decision(ct, cmax)
                coverage = RD.plume_coverage_area_km2(LAT, LON, C, threshold_frac=1e-3)
                png = RD.plot_dispersion(LON, LAT, C, (lat, lon), tgt, name, country,
                                         conc_at_target=ct, reaches=reaches, u_ms=um, v_ms=vm)
                self._json({"ok": True, "name": name, "country": country,
                            "mean_u": round(um, 2), "mean_v": round(vm, 2),
                            "mean_speed": round(math.hypot(um, vm), 2),
                            "spread_deg": round(spread, 1),
                            "engine": "gaussian", "gaussian_meta": gaussian_meta,
                            "wind_mode": wind_mode, "wind_observations": nobs,
                            "reaches": bool(reaches), "receptor_ratio": round(ratio, 5),
                            "receptor_activity": ct,
                            "reach_activity_setting": reach_setting,
                            "coverage_area_km2": round(coverage["area_km2"], 1),
                            "coverage_cells": coverage["n_cells"],
                            "coverage_threshold_pct": 0.1,
                            "half_life_h": hl,
                            "fig": "data:image/png;base64," + base64.b64encode(png).decode()})
            elif u.path == "/api/traj_rain":
                res = extract_traj_weather("tp")
                if res.get("error"):
                    self._json(res); return
                wx = _TRAJ_CACHE.get("weather")
                rbt = wx["rbt"] if wx else {}
                lbls = wx.get("labels", {}) if wx else {}
                if not rbt:
                    self._json({"error": "No trajectory precipitation data."}); return
                # available locations (from Section 2 / last trajectory run)
                locations = [{"id": str(tid), "name": str(lbls.get(tid, tid))} for tid in rbt]
                sel = g("traj")
                sel_tid = None
                for tid in rbt:
                    if sel is not None and (str(tid) == sel or str(lbls.get(tid, tid)) == sel):
                        sel_tid = tid; break
                if sel_tid is None:
                    sel_tid = next(iter(rbt))
                rows = []
                for tid, seq in rbt.items():
                    seq2 = sorted(seq, key=lambda r: r.get("age_h", 0), reverse=True)
                    rain = [max(r.get("wx") or 0.0, 0.0) for r in seq2]
                    times = [f"{abs(r.get('age_h', 0)):.0f}h" for r in seq2]
                    rp = RD.rain_along_path(times, [r["latitude"] for r in seq2],
                                            [r["longitude"] for r in seq2], rain)
                    rows.append({"id": str(tid), "trajectory": str(lbls.get(tid, tid)),
                                 "total_mm": rp["total_mm"], "wet_dep_frac": rp["wet_dep_frac"],
                                 "n": rp["n"]})
                seqs = sorted(rbt[sel_tid], key=lambda r: r.get("age_h", 0), reverse=True)
                hours = [float(r.get("age_h", 0)) for r in seqs]
                elev = [float(r.get("elevation_m", 0.0)) for r in seqs]
                precip = [max(r.get("wx") or 0.0, 0.0) for r in seqs]
                label = str(lbls.get(sel_tid, sel_tid))
                png = RD.plot_rain_elev(hours, elev, precip, label=label)
                self._json({"ok": True, "rows": rows, "locations": locations,
                            "selected": str(sel_tid),
                            "outliers_removed": int(sum((wx or {}).get("outliers_removed", {}).values())),
                            "fig": "data:image/png;base64," + base64.b64encode(png).decode()})
            elif u.path == "/api/traj_stability":
                self._json(traj_stability_along_path(g("traj")))
            elif u.path == "/api/multi_risk_reset":
                n = len(_MULTI_SOURCE_RISK)
                _MULTI_SOURCE_RISK.clear()
                _MULTI_CACHE.pop("last", None)
                self._json({"reset": True, "cleared": n})
            elif u.path == "/api/multi_dispersion_progress":
                progress_id = str(g("id") or "")
                snapshot = job_progress_snapshot(
                    _MULTI_PROGRESS, progress_id, "Waiting for the run to start.")
                self._json({"ok": True, **snapshot})
            elif u.path == "/api/multi_dose_map":
                result = render_multi_cumulative_dose_map(g("id"))
                if not result.get("ok"):
                    self._send(404, "text/plain", str(result.get("error", "Dose map unavailable")).encode("utf-8")); return
                self._send(200, "image/png", result["png"])
            elif u.path == "/api/multi_district_rate_plot":
                result = render_multi_district_rate_plot(g("id"), g("district"))
                if not result.get("ok"):
                    self._send(404, "text/plain", str(result.get(
                        "error", "District dose-rate plot unavailable")).encode("utf-8")); return
                png = result.pop("png")
                self._json({**result, "fig": "data:image/png;base64," +
                            base64.b64encode(png).decode()})
            elif u.path == "/api/multi_dispersion":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                try:
                    import_folders = json.loads(g("importfolders") or "[]")
                    if not isinstance(import_folders, list):
                        import_folders = []
                except (TypeError, ValueError, json.JSONDecodeError):
                    import_folders = []
                try:
                    erms_weight_sets = json.loads(g("ermsweights") or "[]")
                    if not isinstance(erms_weight_sets, list):
                        erms_weight_sets = []
                except (TypeError, ValueError, json.JSONDecodeError):
                    erms_weight_sets = []
                progress_id = str(g("progressid") or "")
                res = run_multi_dispersion(lat, lon, g("name") or "NPP",
                        g("country") or "Malaysia", g("start"), g("end"),
                        int(g("every", "24")), int(g("runhours", "120")),
                        g("source") or "ERA5",
                        (json.loads(g("nuclides")) if g("nuclides") else None),
                        grid_res=float(g("gridres", "0.25")),
                        grid_span=float(g("gridspan", "60")),
                        out_every=int(g("outevery", "6")),
                        numpar=int(g("numpar", "2500")), maxpar=int(g("maxpar", "500000")),
                        max_runs=int(g("maxruns", "200")),
                        j_target=float(g("jtarget", "0.80")),
                        max_new_erms=int(g("maxnew", "20")),
                        erms_strategy=g("ermsstrategy") or "existing_add",
                        erms_include_j3=(g("includej3", "1") in ("1", "true", "yes", "on")),
                        erms_weight_sets=erms_weight_sets,
                        relate_weather=(g("relweather", "0") == "1"),
                        archive_txt=(g("archivetxt", "0") == "1"),
                        import_data=(g("importdata", "0") == "1"),
                        import_folder=g("importfolder"),
                        import_folders=import_folders,
                        focus_traj=(g("focustraj", "0") == "1"),
                        focus_buffer_km=float(g("focusbuffer", "100")),
                        min_import_file_kb=float(g("minfilekb", "10000")),
                        progress_id=progress_id,
                        stored_erms_layout_id=(g("storederms") or None))
                self._json(res)
            elif u.path == "/api/multi_dispersion_save":
                last = _MULTI_CACHE.get("last")
                if not last:
                    self._send(400, "text/plain", b"Run the multi-dispersion first."); return
                os.makedirs(DISP_OUT, exist_ok=True)
                base = f"multidisp_{last['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(DISP_OUT, base + "_frequency.csv"), "w", encoding="utf-8") as fh:
                    fh.write("lat,lon,frequency\n")
                    for la, lo, fr in zip(last["lats"], last["lons"], last["freq"]):
                        fh.write(f"{la},{lo},{fr}\n")
                import csv
                with open(os.path.join(DISP_OUT, base + "_districts.csv"), "w",
                          newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow([
                        "district", "state", "frequency", "max_deposition",
                        "max_air_conc", "max_DG_cumulative_dose_mSv",
                        "average_DG_cumulative_dose_mSv",
                        "std_DG_cumulative_dose_mSv",
                        "date_maximum_dose_UTC",
                        "start_accident_date_UTC",
                        "major_NPP_contributor_by_frequency",
                        "major_NPP_contributor_by_maximum_dose",
                        "population", "risk_index", "preset_zone",
                    ])
                    writer.writerows(last["dist_freq"])
                start_date_csv = None; start_date_png_name = None
                if last.get("start_date_analysis"):
                    start_date_csv = base + "_dose_by_accident_start_date.csv"
                    start_date_keys = [
                        "start_utc", "start_accident_date",
                        "imported_dispersion_scenarios", "events_reached",
                        "reach_evaluated_scenarios", "dose_scenarios",
                        "npps", "met_datasets", "maximum_global_dose_msv",
                        "mean_global_dose_msv", "std_global_dose_msv",
                        "maximum_receptor_dose_msv", "mean_receptor_dose_msv",
                        "std_receptor_dose_msv", "districts_with_overall_maximum",
                        "maximum_attributed_district_dose_msv",
                        "mean_attributed_district_dose_msv",
                        "std_attributed_district_dose_msv"]
                    with open(os.path.join(DISP_OUT, start_date_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(start_date_keys)
                        for row in last["start_date_analysis"]:
                            writer.writerow([
                                ";".join(row.get(key, []))
                                if key in ("npps", "met_datasets") else row.get(key)
                                for key in start_date_keys])
                if last.get("start_date_png"):
                    start_date_png_name = base + "_dose_by_accident_start_date.png"
                    with open(os.path.join(DISP_OUT, start_date_png_name), "wb") as fh:
                        fh.write(last["start_date_png"])
                existing_erms_csv = None; existing_erms_png_name = None
                existing_erms_station_total_j1_j2_png_name = None
                existing_erms_no_redundancy_png_name = None
                existing_erms_full_components_png_name = None
                if last.get("existing_erms_analysis"):
                    existing_erms_csv = base + "_existing_erms_performance.csv"
                    erms_keys = [
                        "station", "lat", "lon", "coverage_radius_km",
                        "covered_risk_districts", "uniquely_covered_risk_districts",
                        "captured_risk", "captured_risk_fraction", "unique_risk",
                        "unique_risk_fraction", "scenario_detections",
                        "scenario_denominator", "scenario_detection_rate",
                        "station_total_J1", "station_total_J2", "station_total_J1_J2",
                        "covered_population", "mean_passage_frequency",
                        "std_passage_frequency", "maximum_dose_msv",
                        "mean_positive_dose_msv", "std_positive_dose_msv",
                        "nearest_existing_erms_km", "erms_within_100km",
                        "mean_redundancy_penalty", "std_redundancy_penalty",
                        "leave_one_out_delta_J",
                        "leave_one_out_delta_J_no_redundancy",
                        "leave_one_out_delta_J1", "leave_one_out_delta_J2",
                        "leave_one_out_delta_J3", "weighted_delta_J1",
                        "weighted_delta_J2", "weighted_delta_J3"]
                    with open(os.path.join(DISP_OUT, existing_erms_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(erms_keys)
                        for row in last["existing_erms_analysis"]:
                            writer.writerow([row.get(key) for key in erms_keys])
                if last.get("existing_erms_png"):
                    existing_erms_png_name = base + "_existing_erms_performance.png"
                    with open(os.path.join(DISP_OUT, existing_erms_png_name), "wb") as fh:
                        fh.write(last["existing_erms_png"])
                if last.get("existing_erms_station_total_j1_j2_png"):
                    existing_erms_station_total_j1_j2_png_name = \
                        base + "_existing_erms_station_total_J1_J2.png"
                    with open(os.path.join(
                            DISP_OUT, existing_erms_station_total_j1_j2_png_name), "wb") as fh:
                        fh.write(last["existing_erms_station_total_j1_j2_png"])
                if last.get("existing_erms_no_redundancy_png"):
                    existing_erms_no_redundancy_png_name = \
                        base + "_existing_erms_no_redundancy.png"
                    with open(os.path.join(DISP_OUT, existing_erms_no_redundancy_png_name),
                              "wb") as fh:
                        fh.write(last["existing_erms_no_redundancy_png"])
                if last.get("existing_erms_full_components_png"):
                    existing_erms_full_components_png_name = \
                        base + "_existing_erms_weighted_J1_J2_J3.png"
                    with open(os.path.join(DISP_OUT, existing_erms_full_components_png_name),
                              "wb") as fh:
                        fh.write(last["existing_erms_full_components_png"])
                zone_csv = None; zone_png_name = None
                if last.get("zone_analysis"):
                    zone_csv = base + "_district_zone_assessment.csv"
                    zone_keys = ["zone", "total_districts", "affected_districts",
                                 "district_coverage", "events_reaching_zone",
                                 "frequency_denominator", "passage_frequency",
                                 "mean_district_frequency", "std_district_frequency",
                                 "total_population",
                                 "affected_population", "population_coverage",
                                 "dose_districts", "max_dose_msv", "mean_dose_msv",
                                 "std_dose_msv",
                                 "max_deposition", "max_air_concentration",
                                 "mean_risk_index", "std_risk_index", "max_risk_index"]
                    with open(os.path.join(DISP_OUT, zone_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(zone_keys)
                        for row in last["zone_analysis"]:
                            writer.writerow([row.get(key) for key in zone_keys])
                if last.get("zone_png"):
                    zone_png_name = base + "_district_zone_assessment.png"
                    with open(os.path.join(DISP_OUT, zone_png_name), "wb") as fh:
                        fh.write(last["zone_png"])
                top_district_csv = None
                top_district_png_name = None
                zone_distribution_csv = None
                zone_distribution_png_name = None
                if last.get("top_district_rankings"):
                    top_district_csv = base + "_top10_district_rankings.csv"
                    with open(os.path.join(DISP_OUT, top_district_csv), "w",
                              newline="", encoding="utf-8") as fh:
                        writer = csv.writer(fh)
                        writer.writerow([
                            "rank", "frequency_district", "frequency_state",
                            "frequency_zone", "frequency",
                            "dose_district", "dose_state", "dose_zone",
                            "maximum_cumulative_dose_mSv",
                            "population_district", "population_state",
                            "population_zone", "population"])
                        for row in last["top_district_rankings"]:
                            frequency = row.get("frequency") or {}
                            dose = row.get("dose") or {}
                            population = row.get("population") or {}
                            writer.writerow([
                                row.get("rank"), frequency.get("district"),
                                frequency.get("state"), frequency.get("zone"),
                                frequency.get("value"), dose.get("district"),
                                dose.get("state"), dose.get("zone"), dose.get("value"),
                                population.get("district"), population.get("state"),
                                population.get("zone"), population.get("value")])
                if last.get("top_district_png"):
                    top_district_png_name = base + "_top10_district_rankings.png"
                    with open(os.path.join(DISP_OUT, top_district_png_name), "wb") as fh:
                        fh.write(last["top_district_png"])
                if last.get("zone_metric_distribution"):
                    zone_distribution_csv = base + "_district_metric_distribution_by_zone.csv"
                    zone_keys = ["zone", "affected_districts", "frequency_sum",
                                 "frequency_share", "dose_sum_msv", "dose_share",
                                 "population", "population_share"]
                    with open(os.path.join(DISP_OUT, zone_distribution_csv), "w",
                              newline="", encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(zone_keys)
                        for row in last["zone_metric_distribution"]:
                            writer.writerow([row.get(key) for key in zone_keys])
                if last.get("zone_metric_distribution_png"):
                    zone_distribution_png_name = base + "_district_metric_distribution_by_zone.png"
                    with open(os.path.join(DISP_OUT, zone_distribution_png_name), "wb") as fh:
                        fh.write(last["zone_metric_distribution_png"])
                district_metric_png_names = []
                for metric, png in (last.get("district_metric_pngs") or {}).items():
                    if not png:
                        continue
                    safe_metric = re.sub(r"[^A-Za-z0-9_-]+", "_", str(metric)).strip("_")
                    png_name = base + f"_district_{safe_metric}.png"
                    with open(os.path.join(DISP_OUT, png_name), "wb") as fh:
                        fh.write(png)
                    district_metric_png_names.append(png_name)
                distance_csv = None; distance_analysis_csv = None; distance_png_name = None
                if last.get("district_distance"):
                    import csv
                    distance_csv = base + "_district_frequency_vs_distance.csv"
                    keys = ["district", "state", "centroid_lat", "centroid_lon",
                            "distance_km", "passages", "n_runs",
                            "frequency_denominator", "frequency"]
                    with open(os.path.join(DISP_OUT, distance_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        w = csv.writer(fh); w.writerow(keys)
                        for row in last["district_distance"]:
                            w.writerow([row.get(k) for k in keys])
                    da = last.get("distance_analysis") or {}
                    distance_analysis_csv = base + "_distance_analysis.csv"
                    with open(os.path.join(DISP_OUT, distance_analysis_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        w = csv.writer(fh); w.writerow(["scope", "metric", "value"])
                        for scope in ("all", "affected_only"):
                            for metric, value in (da.get(scope) or {}).items():
                                w.writerow([scope, metric, value])
                        for metric in ("n_districts", "n_affected", "weighted_mean_distance_km",
                                       "slope_percentage_points_per_1000km", "interpretation",
                                       "threshold_pct", "distance_definition"):
                            w.writerow(["summary", metric, da.get(metric)])
                if last.get("distance_png"):
                    distance_png_name = base + "_district_frequency_vs_distance.png"
                    with open(os.path.join(DISP_OUT, distance_png_name), "wb") as fh:
                        fh.write(last["distance_png"])
                with open(os.path.join(DISP_OUT, base + "_risk_sources.csv"), "w", encoding="utf-8") as fh:
                    fh.write("source\n")
                    for source_name in last.get("risk_sources", []):
                        fh.write(str(source_name).replace("\n", " ") + "\n")
                with open(os.path.join(DISP_OUT, base + "_coverage_area.csv"), "w", encoding="utf-8") as fh:
                    fh.write("metric,area_km2\n")
                    fh.write(f"union_any_scenario,{last.get('coverage_area_km2', 0.0)}\n")
                    fh.write(f"mean_per_scenario,{last.get('mean_scenario_area_km2', 0.0)}\n")
                    fh.write(f"std_per_scenario,{last.get('std_scenario_area_km2', 0.0)}\n")
                    fh.write(f"maximum_per_scenario,{last.get('max_scenario_area_km2', 0.0)}\n")
                with open(os.path.join(DISP_OUT, base + "_coverage_by_accident_date.csv"),
                          "w", encoding="utf-8") as fh:
                    fh.write("nuclear_accident_date_utc,area_covered_km2,status\n")
                    for stamp, area in last.get("coverage_timeline", []):
                        status = "completed" if area is not None else "failed"
                        fh.write(f"{stamp},{'' if area is None else area},{status}\n")
                npp_comparison_csv = None; npp_comparison_png_name = None
                if last.get("npp_comparison"):
                    import csv
                    npp_comparison_csv = base + "_npp_contribution.csv"
                    npp_keys = ["npp", "met", "runs", "frequency_denominator",
                                "events_reached", "reach_frequency",
                                "districts_affected", "population_affected",
                                "maximum_dose_msv", "mean_dose_msv", "std_dose_msv",
                                "dose_observations"]
                    with open(os.path.join(DISP_OUT, npp_comparison_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(npp_keys)
                        for row in last["npp_comparison"]:
                            writer.writerow([";".join(row.get(key, [])) if key == "met"
                                             else row.get(key) for key in npp_keys])
                if last.get("npp_comparison_png"):
                    npp_comparison_png_name = base + "_npp_contribution.png"
                    with open(os.path.join(DISP_OUT, npp_comparison_png_name), "wb") as fh:
                        fh.write(last["npp_comparison_png"])
                npp_timeline_csv = None; npp_timeline_png_name = None
                if last.get("npp_timeline"):
                    import csv
                    npp_timeline_csv = base + "_reach_timeline_by_npp.csv"
                    with open(os.path.join(DISP_OUT, npp_timeline_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        writer = csv.writer(fh); writer.writerow(["npp", "met", "start_utc", "reached"])
                        for row in last["npp_timeline"]:
                            writer.writerow([row.get("npp"), row.get("met"),
                                             row.get("start_utc"), row.get("reached")])
                if len(last.get("npp_comparison") or []) > 1 and last.get("timeline_png"):
                    npp_timeline_png_name = base + "_reach_timeline_by_npp.png"
                    with open(os.path.join(DISP_OUT, npp_timeline_png_name), "wb") as fh:
                        fh.write(last["timeline_png"])
                ro = last.get("risk_opt") or {}
                if ro.get("before") and ro.get("after"):
                    with open(os.path.join(DISP_OUT, base + "_layout_performance.csv"), "w", newline="", encoding="utf-8") as fh:
                        import csv
                        writer = csv.writer(fh)
                        writer.writerow(["metric", "current_existing_layout", "chosen_optimized_layout"])
                        for k in ("J", "J1", "J2", "J3", "covered"):
                            writer.writerow([k, ro["before"].get(k), ro["after"].get(k)])
                        writer.writerow(["strategy", "", ro.get("strategy")])
                        writer.writerow(["strategy_label", "", ro.get("strategy_label")])
                        writer.writerow(["target_J", "", ro.get("j_target")])
                        writer.writerow(["target_reached", "", ro.get("target_reached")])
                        writer.writerow(["final_detector_count", ro.get("n_existing"),
                                         ro.get("final_detector_count")])
                        writer.writerow(["limit_meaning", "", ro.get("limit_meaning")])
                        writer.writerow(["stop_reason", "", ro.get("stop_reason")])
                    objective_trace_csv = base + "_objective_vs_detectors.csv"
                    with open(os.path.join(DISP_OUT, objective_trace_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        import csv
                        keys = ["n_new", "n_detectors", "district", "marginal_dJ",
                                "J", "J1", "J2", "J3", "covered"]
                        writer = csv.writer(fh); writer.writerow(keys)
                        for row in ro.get("trace", []):
                            writer.writerow([row.get(k) for k in keys])
                    objective_png_name = None
                    if last.get("objective_png"):
                        objective_png_name = base + "_objective_vs_detectors.png"
                        with open(os.path.join(DISP_OUT, objective_png_name), "wb") as fh:
                            fh.write(last["objective_png"])
                else:
                    objective_trace_csv = None; objective_png_name = None
                erms_robustness_csv = None
                erms_robustness_sites_csv = None
                erms_combination_sites_csv = None
                erms_consensus_csv = None
                erms_consensus_performance_csv = None
                erms_robustness_png_name = None
                erms_robustness = last.get("erms_robustness") or {}
                if erms_robustness.get("rows"):
                    erms_robustness_csv = base + "_erms_weight_robustness.csv"
                    robust_keys = ["no", "name", "alpha", "beta", "gamma", "include_j3",
                                   "coverage_radius_km",
                                   "J", "J1", "J2", "J3", "covered", "n_detectors",
                                   "n_selected", "target_reached", "stop_reason"]
                    with open(os.path.join(DISP_OUT, erms_robustness_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        import csv
                        writer = csv.writer(fh); writer.writerow(robust_keys + ["selected_sites"])
                        for row in erms_robustness["rows"]:
                            writer.writerow([row.get(k) for k in robust_keys] + [
                                "; ".join(str(v) for v in (row.get("selected_sites") or []))
                            ])
                    erms_combination_sites_csv = base + "_erms_weight_combination_sites.csv"
                    with open(os.path.join(DISP_OUT, erms_combination_sites_csv), "w",
                              newline="", encoding="utf-8") as fh:
                        import csv
                        detail_keys = ["order", "name", "state", "lat", "lon", "risk_index",
                                       "marginal_dJ", "new_covered", "covered",
                                       "J", "J1", "J2", "J3"]
                        writer = csv.writer(fh)
                        writer.writerow(["weight_set_no", "weight_set_name"] + detail_keys)
                        for config in erms_robustness["rows"]:
                            for detail in config.get("selected_details") or []:
                                writer.writerow([config.get("no"), config.get("name")] +
                                                [detail.get(k) for k in detail_keys])
                if erms_robustness.get("site_stability"):
                    erms_robustness_sites_csv = base + "_erms_site_selection_stability.csv"
                    with open(os.path.join(DISP_OUT, erms_robustness_sites_csv), "w", newline="",
                              encoding="utf-8") as fh:
                        import csv
                        writer = csv.writer(fh)
                        writer.writerow(["site", "state", "lat", "lon",
                                         "selected_weight_sets", "total_weight_sets",
                                         "selection_frequency", "mean_selection_order",
                                         "mean_marginal_dJ", "selected_by",
                                         "spatial_selected_weight_sets",
                                         "spatial_selection_frequency",
                                         "spatial_mean_selection_order",
                                         "consistency_class", "nearby_variants",
                                         "spatially_supported_by"])
                        for row in erms_robustness["site_stability"]:
                            writer.writerow([row.get("site"), row.get("state"),
                                             row.get("lat"), row.get("lon"),
                                             row.get("selected_count"), row.get("n_weight_sets"),
                                             row.get("selection_frequency"),
                                             row.get("mean_selection_order"),
                                             row.get("mean_marginal_dJ"),
                                             "; ".join(row.get("selected_by") or []),
                                             row.get("spatial_selected_count"),
                                             row.get("spatial_selection_frequency"),
                                             row.get("spatial_mean_selection_order"),
                                             row.get("consistency_class"),
                                             "; ".join(row.get("nearby_variants") or []),
                                             "; ".join(row.get("spatial_selected_by") or [])])
                if erms_robustness.get("consensus_suggestions"):
                    erms_consensus_csv = base + "_erms_consensus_suggestion.csv"
                    with open(os.path.join(DISP_OUT, erms_consensus_csv), "w",
                              newline="", encoding="utf-8") as fh:
                        import csv
                        consensus_keys = ["rank", "selection_step", "site", "state",
                                          "lat", "lon", "risk_index",
                                          "selected_count", "n_weight_sets",
                                          "selection_frequency", "mean_selection_order",
                                          "mean_marginal_dJ", "spatial_selected_count",
                                          "spatial_selection_frequency",
                                          "spatial_mean_selection_order", "consistency_class",
                                          "nearest_prior_consensus_km",
                                          "mean_cross_set_delta_J", "min_cross_set_delta_J",
                                          "mean_cross_set_J_after", "robust_core"]
                        writer = csv.writer(fh)
                        writer.writerow(consensus_keys + ["selected_by",
                                                          "spatially_supported_by",
                                                          "nearby_variants",
                                                          "nearby_candidates_suppressed"])
                        for row in erms_robustness["consensus_suggestions"]:
                            writer.writerow([row.get(k) for k in consensus_keys] + [
                                "; ".join(row.get("selected_by") or []),
                                "; ".join(row.get("spatial_selected_by") or []),
                                "; ".join(row.get("nearby_variants") or []),
                                "; ".join(
                                    f"{item.get('site')} ({item.get('distance_km')} km)"
                                    for item in (row.get("nearby_candidates_suppressed") or []))])
                if erms_robustness.get("final_consensus_performance"):
                    erms_consensus_performance_csv = base + "_erms_consensus_performance.csv"
                    performance_keys = ["no", "name", "alpha", "beta", "gamma",
                                        "coverage_radius_km", "J", "J1", "J2", "J3",
                                        "covered", "n_detectors"]
                    with open(os.path.join(DISP_OUT, erms_consensus_performance_csv), "w",
                              newline="", encoding="utf-8") as fh:
                        import csv
                        writer = csv.writer(fh); writer.writerow(performance_keys)
                        for row in erms_robustness["final_consensus_performance"]:
                            writer.writerow([row.get(k) for k in performance_keys])
                if last.get("erms_robustness_png"):
                    erms_robustness_png_name = base + "_erms_weight_robustness.png"
                    with open(os.path.join(DISP_OUT, erms_robustness_png_name), "wb") as fh:
                        fh.write(last["erms_robustness_png"])
                erms_weight_map_png_names = []
                for map_row in last.get("erms_weight_map_pngs") or []:
                    if not map_row.get("png"):
                        continue
                    map_label = re.sub(r"[^A-Za-z0-9._-]+", "_",
                                       str(map_row.get("name") or "weight_set")).strip("_")
                    map_name = (f"{base}_erms_weight_{int(map_row.get('no') or 0):02d}_"
                                f"{map_label}_coverage.png")
                    with open(os.path.join(DISP_OUT, map_name), "wb") as fh:
                        fh.write(map_row["png"])
                    erms_weight_map_png_names.append(map_name)
                erms_consensus_map_png_name = None
                if last.get("erms_consensus_map_png"):
                    erms_consensus_map_png_name = base + "_erms_consensus_coverage.png"
                    with open(os.path.join(DISP_OUT, erms_consensus_map_png_name), "wb") as fh:
                        fh.write(last["erms_consensus_map_png"])
                suggested_csv = None
                if last.get("suggested"):
                    suggested_csv = base + "_suggested_erms.csv"
                    with open(os.path.join(DISP_OUT, suggested_csv), "w", newline="", encoding="utf-8") as fh:
                        import csv
                        writer = csv.writer(fh)
                        writer.writerow(["strategy", "order", "district", "state", "lat", "lon",
                                         "thresholded_passage_frequency", "max_DG_dose_mSv",
                                         "population", "risk_index", "marginal_dJ",
                                         "new_covered", "total_covered", "J", "J1", "J2", "J3"])
                        for k, v in enumerate(last["suggested"], 1):
                            writer.writerow([ro.get("strategy"), k, v["name"], v["state"],
                                             v["lat"], v["lon"], v.get("frequency"),
                                             v.get("max_dose"), v.get("population"),
                                             v.get("risk_index"), v.get("gain"),
                                             v.get("new_covered"), v.get("covered"),
                                             v.get("J"), v.get("J1"), v.get("J2"), v.get("J3")])
                if last.get("vuln"):
                    with open(os.path.join(DISP_OUT, base + "_vulnerability.csv"), "w", encoding="utf-8") as fh:
                        fh.write("district,state,lat,lon,current_source_thresholded_passage_freq,current_source_max_DG_cumulative_dose_mSv,population,current_freq_norm,current_dose_norm,combined_freq_norm,combined_dose_norm,population_norm,source_risk_index,nearest_erms,nearest_km,covered,combined_risk_index\n")
                        for v in last["vuln"]:
                            fh.write(",".join(str(x) for x in [v["name"], v["state"], v["lat"], v["lon"],
                                     v["freq"], v.get("max_dose"), v["population"], v.get("freq_norm"),
                                     v.get("dose_norm"), v.get("combined_freq_norm"),
                                     v.get("combined_dose_norm"), v.get("population_norm"),
                                     v.get("source_risk"), v.get("nearest_erms"),
                                     v.get("nearest_km"), v["covered"], v["vulnerability"]]) + "\n")
                corr = last.get("corr") or {}
                if corr.get("ok") and corr.get("table"):
                    with open(os.path.join(DISP_OUT, base + "_weather_correlation.csv"), "w", encoding="utf-8") as fh:
                        fh.write("weather_predictor,dispersion_outcome,pearson_r,pearson_ci_low,pearson_ci_high,pearson_p,pearson_p_display,pearson_q_fdr,pearson_q_display,spearman_rho,spearman_p,spearman_p_display,spearman_q_fdr,spearman_q_display,spearman_p_method,n,effect_magnitude,evidence,closely_related\n")
                        for t in corr["table"]:
                            fh.write(",".join(str(x) for x in [t["pred"], t["out"], t["r"],
                                     t.get("ci_low"), t.get("ci_high"), t["p"],
                                     t.get("p_text"), t.get("q_fdr"), t.get("q_text"),
                                     t["rho"], t.get("rho_p"), t.get("rho_p_text"),
                                     t.get("rho_q_fdr"), t.get("rho_q_text"),
                                     t.get("rho_p_method"), t["n"],
                                     t.get("effect_magnitude"), t.get("evidence"),
                                     t.get("closely_related")]) + "\n")
                if last.get("records"):
                    keys = ["accident_date", "coverage_area_km2",
                            "speed", "align", "dir_std", "blh", "precip", "stability_ri",
                            "reached", "n_districts", "max_conc", "max_dep", "max_tot"]
                    with open(os.path.join(DISP_OUT, base + "_run_records.csv"), "w", encoding="utf-8") as fh:
                        fh.write(",".join(keys) + "\n")
                        for rec in last["records"]:
                            fh.write(",".join(str(rec.get(k)) for k in keys) + "\n")
                iterative_outcomes_csv = None
                relation_name = base + "_iterative_outcomes.csv"
                if save_iterative_outcomes_csv(
                        os.path.join(DISP_OUT, relation_name),
                        last.get("weather_relation")):
                    iterative_outcomes_csv = relation_name
                self._json({"saved": True, "folder": "dispersion_output",
                            "freq_csv": base + "_frequency.csv", "dist_csv": base + "_districts.csv",
                            "coverage_csv": base + "_coverage_area.csv",
                            "coverage_date_csv": base + "_coverage_by_accident_date.csv",
                            "npp_comparison_csv": npp_comparison_csv,
                            "npp_comparison_png": npp_comparison_png_name,
                            "npp_timeline_csv": npp_timeline_csv,
                            "npp_timeline_png": npp_timeline_png_name,
                            "distance_csv": distance_csv,
                            "distance_analysis_csv": distance_analysis_csv,
                            "distance_png": distance_png_name,
                            "district_metric_pngs": district_metric_png_names,
                            "start_date_csv": start_date_csv,
                            "start_date_png": start_date_png_name,
                            "existing_erms_csv": existing_erms_csv,
                            "existing_erms_png": existing_erms_png_name,
                            "existing_erms_station_total_j1_j2_png": existing_erms_station_total_j1_j2_png_name,
                            "existing_erms_no_redundancy_png": existing_erms_no_redundancy_png_name,
                            "existing_erms_full_components_png": existing_erms_full_components_png_name,
                            "zone_csv": zone_csv, "zone_png": zone_png_name,
                            "top_district_csv": top_district_csv,
                            "top_district_png": top_district_png_name,
                            "zone_distribution_csv": zone_distribution_csv,
                            "zone_distribution_png": zone_distribution_png_name,
                            "iterative_outcomes_csv": iterative_outcomes_csv,
                            "objective_trace_csv": objective_trace_csv,
                            "objective_png": objective_png_name,
                            "erms_robustness_csv": erms_robustness_csv,
                            "erms_robustness_sites_csv": erms_robustness_sites_csv,
                            "erms_combination_sites_csv": erms_combination_sites_csv,
                            "erms_consensus_csv": erms_consensus_csv,
                            "erms_consensus_performance_csv": erms_consensus_performance_csv,
                            "erms_robustness_png": erms_robustness_png_name,
                            "erms_weight_map_pngs": erms_weight_map_png_names,
                            "erms_consensus_map_png": erms_consensus_map_png_name,
                            "vuln_csv": base + "_vulnerability.csv",
                            "suggested_csv": suggested_csv})
            elif u.path == "/api/full_sim":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                res = full_simulation(lat, lon, g("name") or "NPP",
                                      g("country") or "Malaysia",
                                      g("start", "20220801"), int(g("hour", "0")),
                                      int(g("days", "5")), g("source") or "ERA5",
                                      nuclides=(json.loads(g("nuclides")) if g("nuclides") else None),
                                      numpar=int(g("numpar", "2500")),
                                      maxpar=int(g("maxpar", "500000")),
                                      part_output=(g("particles") == "1"),
                                      make_kmz=(g("kmz") == "1"))
                self._json(res)
            elif u.path == "/api/eulerian":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                res = run_eulerian(lat, lon, g("name") or "NPP", g("country") or "Malaysia",
                                   g("start", "20220801"), int(g("hour", "0")),
                                   int(g("days", "5")), g("source") or "ERA5",
                                   half_life_h=float(g("halflife", "192")),
                                   K=float(g("kdiff", "5000")),
                                   v_dep=float(g("vdep", "0.005")))
                self._json(res)
            elif u.path == "/api/dose_pipeline":
                try:
                    lat = float(g("lat")); lon = float(g("lon"))
                except (TypeError, ValueError):
                    self._send(400, "text/plain", b"Valid source lat/lon required."); return
                res = run_dose_pipeline(lat, lon, g("name") or "NPP", g("country") or "Malaysia",
                                        g("start", "20221220"), int(g("hour", "0")),
                                        int(g("runhours", "121")), g("source") or "NCEP",
                                        cs137=float(g("cs137", "4.7e13")),
                                        i131=float(g("i131", "1.0e15")),
                                        numpar=int(g("numpar", "15000")),
                                        maxpar=int(g("maxpar", "150000")))
                self._json(res)
            elif u.path == "/api/dose_save":
                last = _DOSE_CACHE.get("last")
                if not last or not last.get("rows"):
                    self._send(400, "text/plain", b"Run the dose pipeline first."); return
                os.makedirs(DOSE_OUT, exist_ok=True)
                base = f"dose_{last['tag']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
                with open(os.path.join(DOSE_OUT, base + "_districts.csv"), "w", encoding="utf-8") as fh:
                    fh.write("district,state,lat,lon,cumulative_dose_mSv,rate_dose_mSvh\n")
                    for r in last["rows"]:
                        fh.write(",".join(str(x) for x in [r["name"], r["state"], r["lat"], r["lon"],
                                 r["cum_mSv"], r["rate_mSvh"]]) + "\n")
                self._json({"saved": True, "folder": "dose_output", "csv": base + "_districts.csv"})
            else:
                self._send(404, "text/plain", b"Not found")
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                if u.path == "/api/multi_dispersion":
                    update_multi_progress(g("progressid"), "error", str(e),
                                          status="error", done=True)
                elif u.path == "/api/cluster":
                    update_cluster_progress(g("progressid"), "error", str(e),
                                            status="error", done=True)
            except Exception:
                pass
            self._send(500, "text/plain", str(e).encode("utf-8"))


def main():
    lan_ip = local_lan_ip()
    print("=" * 60)
    print(" Weather Dashboard App (+ Geostatistical & Wind-Direction Analysis)")
    print(f"   cartopy: {'ADA' if HAS_CARTOPY else 'TIADA (guna land-sea mask + grid)'}")
    print(f"   Transport target (Malaysia): {MALAYSIA_TARGET}")
    print(f"   Buka:   http://localhost:{PORT}   (Ctrl+C untuk berhenti)")
    if HOST not in ("127.0.0.1", "localhost"):
        print(f"   Android (Wi-Fi sama): http://{lan_ip}:{PORT}")
        print("   Jika Windows Firewall bertanya, benarkan Private networks sahaja.")
        print("   Nota: guna trusted LAN; jangan expose port ini terus ke internet.")
    print("=" * 60)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nBerhenti."); srv.shutdown()


if __name__ == "__main__":
    main()
