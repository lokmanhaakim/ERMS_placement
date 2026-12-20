# -*- coding: utf-8 -*-
"""
geostatAnalysis.py
==================
Analisis geostatistik & statistik untuk data cuaca titik + domain.
Digunakan oleh weatherDashboardApp.py (Bahagian 3: Geostatistical Analysis).

Metrik (tanpa kebergantungan scipy):
  * Statistik deskriptif: n, min, max, julat, mean, median, std, var, P25/P75,
    IQR, CV(%), skewness, kurtosis(excess)
  * Trend masa: regresi linear (slope/hari, R^2, p-value t-test),
    Mann-Kendall (tau, S, z, p hampiran normal)
  * Taburan: ujian kenormalan Jarque-Bera (p = exp(-JB/2))
  * Korelasi antara lokasi: matriks Pearson & Spearman (+ p Pearson)
  * Domain (grid): statistik ruang medan purata-period + trend siri purata-domain

Semua p-value dikira secara analitik (tiada scipy diperlukan).
"""

import io
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Fungsi taburan (pure python) untuk p-value
# --------------------------------------------------------------------------
def _betacf(a, b, x, itmax=200, eps=3e-12):
    qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    """Regularized incomplete beta I_x(a,b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_pvalue_two_sided(t, df):
    """p dua-hujung untuk statistik-t."""
    if df <= 0 or not np.isfinite(t):
        return float("nan")
    return float(_betai(0.5 * df, 0.5, df / (df + t * t)))


def normal_sf(z):
    """P(Z > z) untuk normal piawai."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# --------------------------------------------------------------------------
# Metrik
# --------------------------------------------------------------------------
def _clean(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]


def descriptive_stats(arr):
    a = _clean(arr)
    if a.size == 0:
        return {k: float("nan") for k in
                ["n", "min", "max", "range", "mean", "median", "std", "var",
                 "p25", "p75", "iqr", "cv_pct", "skewness", "kurtosis_excess"]}
    mean = float(np.mean(a)); std = float(np.std(a, ddof=1)) if a.size > 1 else 0.0
    p25 = float(np.percentile(a, 25)); p75 = float(np.percentile(a, 75))
    # skewness & kurtosis (excess) sampel
    m = a - mean
    s2 = np.mean(m**2)
    skew = float(np.mean(m**3) / (s2**1.5)) if s2 > 0 else float("nan")
    kurt = float(np.mean(m**4) / (s2**2) - 3.0) if s2 > 0 else float("nan")
    return {
        "n": int(a.size),
        "min": float(np.min(a)), "max": float(np.max(a)),
        "range": float(np.max(a) - np.min(a)),
        "mean": mean, "median": float(np.median(a)),
        "std": std, "var": float(std**2),
        "p25": p25, "p75": p75, "iqr": float(p75 - p25),
        "cv_pct": float(std / mean * 100.0) if mean != 0 else float("nan"),
        "skewness": skew, "kurtosis_excess": kurt,
    }


def linreg_trend(x, y):
    """Regresi linear y~x. x dalam JAM. Pulang slope/hari, R2, p-value."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]; y = y[ok]
    n = x.size
    if n < 3 or np.ptp(x) == 0:
        return {k: float("nan") for k in ["slope_per_hour", "slope_per_day",
                "intercept", "r2", "p_value", "n"]} | {"n": int(n)}
    xm = x.mean(); ym = y.mean()
    sxx = np.sum((x - xm)**2); sxy = np.sum((x - xm) * (y - ym))
    slope = sxy / sxx
    intercept = ym - slope * xm
    yhat = slope * x + intercept
    ss_res = np.sum((y - yhat)**2); ss_tot = np.sum((y - ym)**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    df = n - 2
    se = math.sqrt(ss_res / df / sxx) if df > 0 and sxx > 0 else float("nan")
    t = slope / se if se and np.isfinite(se) and se > 0 else float("nan")
    p = t_pvalue_two_sided(t, df) if np.isfinite(t) else float("nan")
    return {"slope_per_hour": float(slope), "slope_per_day": float(slope * 24.0),
            "intercept": float(intercept), "r2": float(r2),
            "p_value": float(p), "n": int(n)}


def mann_kendall(y):
    """Ujian trend Mann-Kendall (hampiran normal untuk p)."""
    y = _clean(y)
    n = y.size
    if n < 4:
        return {"tau": float("nan"), "S": float("nan"), "z": float("nan"),
                "p_value": float("nan"), "trend": "insufficient data"}
    s = 0
    for k in range(n - 1):
        s += np.sum(np.sign(y[k + 1:] - y[k]))
    # varians (dengan pelarasan seri ringkas)
    unique, counts = np.unique(y, return_counts=True)
    tie = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - tie) / 18.0
    if s > 0:
        z = (s - 1) / math.sqrt(var_s) if var_s > 0 else 0.0
    elif s < 0:
        z = (s + 1) / math.sqrt(var_s) if var_s > 0 else 0.0
    else:
        z = 0.0
    p = 2.0 * normal_sf(abs(z))
    tau = s / (0.5 * n * (n - 1))
    trend = "increasing" if (p < 0.05 and s > 0) else ("decreasing" if (p < 0.05 and s < 0) else "no significant trend")
    return {"tau": float(tau), "S": float(s), "z": float(z),
            "p_value": float(min(1.0, p)), "trend": trend}


def jarque_bera(arr):
    """Ujian kenormalan Jarque-Bera. p = exp(-JB/2) (chi2, df=2)."""
    a = _clean(arr)
    n = a.size
    if n < 8:
        return {"JB": float("nan"), "p_value": float("nan"), "normal_5pct": None}
    mean = a.mean(); s2 = np.mean((a - mean)**2)
    if s2 == 0:
        return {"JB": 0.0, "p_value": 1.0, "normal_5pct": True}
    S = np.mean((a - mean)**3) / s2**1.5
    K = np.mean((a - mean)**4) / s2**2  # kurtosis biasa
    JB = n / 6.0 * (S**2 + (K - 3.0)**2 / 4.0)
    p = math.exp(-JB / 2.0)
    return {"JB": float(JB), "p_value": float(p), "normal_5pct": bool(p > 0.05)}


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, float)
    ranks[order] = np.arange(1, a.size + 1)
    # purata seri
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size); np.add.at(sums, inv, ranks)
    return sums[inv] / counts[inv]


def pearson_p(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]; y = y[ok]; n = x.size
    if n < 3:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    df = n - 2
    if abs(r) >= 1.0:
        return r, 0.0
    t = r * math.sqrt(df / (1 - r * r))
    return r, t_pvalue_two_sided(t, df)


def correlation_matrices(series_by_loc, names):
    m = len(series_by_loc)
    pear = np.full((m, m), np.nan); spear = np.full((m, m), np.nan)
    pear_p = np.full((m, m), np.nan)
    ranks = [_rankdata(np.nan_to_num(s, nan=np.nanmean(s))) if np.isfinite(s).any() else s
             for s in series_by_loc]
    for i in range(m):
        for j in range(m):
            r, p = pearson_p(series_by_loc[i], series_by_loc[j])
            pear[i, j] = r; pear_p[i, j] = p
            rs, _ = pearson_p(ranks[i], ranks[j])
            spear[i, j] = rs
    return {"names": names,
            "pearson": pear.tolist(), "pearson_p": pear_p.tolist(),
            "spearman": spear.tolist()}


def hours_from_start(times):
    t0 = np.datetime64(times[0].replace(" ", "T"))
    return np.array([(np.datetime64(t.replace(" ", "T")) - t0) / np.timedelta64(1, "h")
                     for t in times], float)


def analyze(times, series_by_loc, names, var_label, unit, domain=None):
    """Analisis penuh titik (+ domain jika diberi)."""
    x = hours_from_start(times)
    point = []
    for i, name in enumerate(names):
        y = np.asarray(series_by_loc[i], float)
        row = {"location": name}
        row["descriptive"] = descriptive_stats(y)
        row["linreg"] = linreg_trend(x, y)
        row["mann_kendall"] = mann_kendall(y)
        row["normality_JB"] = jarque_bera(y)
        point.append(row)
    corr = correlation_matrices(series_by_loc, names) if len(names) >= 2 else None

    dom = None
    if domain is not None:
        field = np.asarray(domain["mean_field"], float)
        fvals = field[np.isfinite(field)]
        dser = np.asarray(domain["domain_mean_series"], float)
        domain_times = domain.get("times")
        dx = hours_from_start(domain_times) if domain_times else x[:len(dser)]
        dom = {
            "spatial_descriptive": descriptive_stats(fvals),
            "spatial_normality_JB": jarque_bera(fvals),
            "domain_mean_linreg": linreg_trend(dx, dser),
            "domain_mean_mann_kendall": mann_kendall(dser),
            "n_grid": int(fvals.size),
        }
    return {"meta": {"variable": var_label, "unit": unit,
                     "n_locations": len(names), "n_times": len(times),
                     "period": [times[0], times[-1]] if times else []},
            "point": point, "correlation": corr, "domain": dom}


# --------------------------------------------------------------------------
# CSV & rajah
# --------------------------------------------------------------------------
def result_to_csv(res):
    out = io.StringIO()
    meta = res["meta"]
    out.write("# Geostatistical Analysis Report\n")
    out.write(f"# Variable,{meta['variable']} ({meta['unit']})\n")
    out.write(f"# Period,{meta['period'][0] if meta['period'] else ''} .. {meta['period'][1] if meta['period'] else ''}\n")
    out.write(f"# n_times,{meta['n_times']},n_locations,{meta['n_locations']}\n")
    out.write(f"# outliers_removed,{meta.get('outliers_removed', 0)},"
              f"domain_outliers_removed,{meta.get('domain_outliers_removed', 0)}\n")
    if meta.get("outliers_by_location"):
        out.write("# outliers_by_location," + "; ".join(
            f"{k}={v}" for k, v in meta["outliers_by_location"].items()) + "\n\n")

    out.write("## Descriptive statistics + trend (per lokasi)\n")
    cols = ["location", "n", "min", "max", "range", "mean", "median", "std", "var",
            "p25", "p75", "iqr", "cv_pct", "skewness", "kurtosis_excess",
            "slope_per_day", "r2", "linreg_p", "MK_tau", "MK_p", "MK_trend",
            "JB", "JB_p", "normal_5pct"]
    out.write(",".join(cols) + "\n")
    for r in res["point"]:
        d = r["descriptive"]; lr = r["linreg"]; mk = r["mann_kendall"]; jb = r["normality_JB"]
        row = [r["location"], d["n"], d["min"], d["max"], d["range"], d["mean"],
               d["median"], d["std"], d["var"], d["p25"], d["p75"], d["iqr"],
               d["cv_pct"], d["skewness"], d["kurtosis_excess"],
               lr["slope_per_day"], lr["r2"], lr["p_value"],
               mk["tau"], mk["p_value"], mk["trend"],
               jb["JB"], jb["p_value"], jb["normal_5pct"]]
        out.write(",".join(_fmt(v) for v in row) + "\n")

    if res.get("correlation"):
        c = res["correlation"]; names = c["names"]
        out.write("\n## Pearson correlation matrix\n,")
        out.write(",".join(names) + "\n")
        for i, nm in enumerate(names):
            out.write(nm + "," + ",".join(_fmt(v) for v in c["pearson"][i]) + "\n")
        out.write("\n## Spearman correlation matrix\n,")
        out.write(",".join(names) + "\n")
        for i, nm in enumerate(names):
            out.write(nm + "," + ",".join(_fmt(v) for v in c["spearman"][i]) + "\n")

    if res.get("domain"):
        dom = res["domain"]; d = dom["spatial_descriptive"]
        out.write("\n## Domain (grid) - statistik ruang medan purata-period\n")
        out.write("metric,value\n")
        for k in ["n", "min", "max", "range", "mean", "median", "std", "var",
                  "p25", "p75", "iqr", "cv_pct", "skewness", "kurtosis_excess"]:
            out.write(f"{k},{_fmt(d[k])}\n")
        out.write(f"n_grid,{dom['n_grid']}\n")
        lr = dom["domain_mean_linreg"]; mk = dom["domain_mean_mann_kendall"]
        out.write(f"domain_mean_slope_per_day,{_fmt(lr['slope_per_day'])}\n")
        out.write(f"domain_mean_r2,{_fmt(lr['r2'])}\n")
        out.write(f"domain_mean_linreg_p,{_fmt(lr['p_value'])}\n")
        out.write(f"domain_mean_MK_tau,{_fmt(mk['tau'])}\n")
        out.write(f"domain_mean_MK_p,{_fmt(mk['p_value'])}\n")
        out.write(f"domain_mean_MK_trend,{mk['trend']}\n")
    return out.getvalue()


def _fmt(v):
    if isinstance(v, float):
        if not np.isfinite(v):
            return "nan"
        return f"{v:.4f}"
    return str(v)


def make_figure(res, times, series_by_loc, names, var_label, unit,
                domain_series=None):
    """Create a publication-style statistical evidence figure."""
    x = hours_from_start(times)
    xt = np.array([np.datetime64(t.replace(" ", "T")) for t in times])
    has_corr = res.get("correlation") is not None
    fig = plt.figure(figsize=(14.5, 11.2), facecolor="white")
    grid = fig.add_gridspec(3, 2, hspace=.36, wspace=.25)
    colours = plt.cm.tab10(np.linspace(0, .9, max(len(names), 1)))

    # (1) timeseries + trend
    ax1 = fig.add_subplot(grid[0, :])
    for i, nm in enumerate(names):
        y = np.asarray(series_by_loc[i], float)
        colour = colours[i]
        ax1.plot(xt, y, marker="o", ms=2.4, lw=1.35, color=colour,
                 alpha=.88, label=nm)
        lr = res["point"][i]["linreg"]
        if np.isfinite(lr.get("slope_per_hour", np.nan)):
            ax1.plot(xt, lr["slope_per_hour"] * x + lr["intercept"], "--",
                     lw=1.15, color=colour, alpha=.82)
    ax1.set_title("A. Temporal evolution and linear trend", loc="left",
                  fontweight="bold")
    ax1.set_xlabel("Time (UTC)")
    ax1.set_ylabel(f"Value ({unit})")
    ax1.grid(axis="y", alpha=.22); ax1.set_axisbelow(True)
    ax1.legend(fontsize=8, ncol=min(4, len(names)), frameon=False,
               loc="upper left")
    fig.autofmt_xdate(rotation=25)

    # (2) taburan (boxplot)
    ax2 = fig.add_subplot(grid[1, 0])
    boxes = ax2.boxplot([_clean(s) for s in series_by_loc], labels=names,
                        showmeans=True, patch_artist=True,
                        meanprops={"marker": "D", "markerfacecolor": "white",
                                   "markeredgecolor": "#172b38", "markersize": 4},
                        medianprops={"color": "#172b38", "linewidth": 1.5})
    for patch, colour in zip(boxes["boxes"], colours):
        patch.set_facecolor(colour); patch.set_alpha(.66)
    ax2.set_title("B. Distribution by location", loc="left", fontweight="bold")
    ax2.set_ylabel(f"Value ({unit})")
    ax2.grid(axis="y", alpha=.22); ax2.set_axisbelow(True)
    for lbl in ax2.get_xticklabels():
        lbl.set_rotation(24); lbl.set_ha("right")

    # (3) matriks korelasi Pearson
    ax3 = fig.add_subplot(grid[1, 1])
    if has_corr:
        pear = np.array(res["correlation"]["pearson"])
        pvals = np.array(res["correlation"].get("pearson_p", np.nan))
        im = ax3.imshow(pear, vmin=-1, vmax=1, cmap="RdBu_r")
        ax3.set_xticks(range(len(names))); ax3.set_yticks(range(len(names)))
        ax3.set_xticklabels(names, rotation=30, ha="right"); ax3.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                star = ("***" if np.isfinite(pvals[i, j]) and pvals[i, j] < .001 else
                        "**" if np.isfinite(pvals[i, j]) and pvals[i, j] < .01 else
                        "*" if np.isfinite(pvals[i, j]) and pvals[i, j] < .05 else "")
                ax3.text(j, i, f"{pear[i,j]:.2f}{star}", ha="center", va="center",
                         color=("white" if abs(pear[i, j]) > .62 else "#172b38"),
                         fontsize=8)
        fig.colorbar(im, ax=ax3, shrink=0.78, label="Pearson r")
        ax3.set_title("C. Between-location Pearson correlation",
                      loc="left", fontweight="bold")
        ax3.text(0, -0.28, "* p<0.05, ** p<0.01, *** p<0.001",
                 transform=ax3.transAxes, fontsize=8, color="#53636c")
    else:
        ax3.axis("off"); ax3.text(0.5, 0.5, "Perlu >= 2 lokasi\nuntuk korelasi",
                                  ha="center", va="center")

    # (4) location means and temporal variability
    ax4 = fig.add_subplot(grid[2, 0])
    means = np.asarray([row["descriptive"]["mean"] for row in res["point"]], float)
    stds = np.asarray([row["descriptive"]["std"] for row in res["point"]], float)
    xpos = np.arange(len(names))
    ax4.bar(xpos, means, yerr=stds, capsize=4, color=colours, alpha=.78,
            edgecolor="white", linewidth=.7)
    ax4.set_xticks(xpos, names, rotation=24, ha="right")
    ax4.set_ylabel(f"Mean ± SD ({unit})")
    ax4.set_title("D. Mean and temporal variability", loc="left",
                  fontweight="bold")
    ax4.grid(axis="y", alpha=.22); ax4.set_axisbelow(True)

    # (5) trend/evidence table keeps all p-values visible, including tiny ones
    ax5 = fig.add_subplot(grid[2, 1]); ax5.axis("off")
    columns = ["Location", "n", "Mean ± SD", "Slope/day", "p(reg)", "MK trend", "MK p"]
    rows = []
    def short_number(value):
        if not np.isfinite(value):
            return "NA"
        magnitude = abs(value)
        if magnitude >= 1000:
            return f"{value / 1000:.2g}k"
        if 0 < magnitude < .01:
            return f"{value:.2e}"
        return f"{value:.3g}"
    for row in res["point"]:
        d, lr, mk = row["descriptive"], row["linreg"], row["mann_kendall"]
        p_fmt = lambda p: ("NA" if not np.isfinite(p) else
                           (f"{p:.2e}" if p < .001 else f"{p:.3f}"))
        rows.append([row["location"], str(d["n"]),
                     f"{short_number(d['mean'])} ± {short_number(d['std'])}",
                     short_number(lr.get("slope_per_day", np.nan)),
                     p_fmt(lr.get("p_value", np.nan)),
                     str(mk.get("trend", "NA")), p_fmt(mk.get("p_value", np.nan))])
    table = ax5.table(cellText=rows, colLabels=columns, cellLoc="center",
                      colLoc="center", loc="center")
    table.auto_set_font_size(False); table.set_fontsize(7.5); table.scale(1, 1.45)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d6e0e5"); cell.set_linewidth(.55)
        if r == 0:
            cell.set_facecolor("#143f55"); cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eef4f6")
    ax5.set_title("E. Trend significance and data support", loc="left",
                  fontweight="bold", pad=8)

    period = res.get("meta", {}).get("period", [])
    period_text = f"{period[0]} to {period[-1]} UTC" if period else "selected period"
    fig.suptitle(f"Geostatistical Analysis | {var_label}\n{period_text}",
                 fontsize=15, fontweight="bold", color="#10394d", y=.99)
    fig.text(.5, .008,
             "Solid lines are filtered observations; dashed lines are linear trends. "
             "Error bars show one standard deviation.",
             ha="center", fontsize=8.5, color="#53636c")
    fig.subplots_adjust(left=.07, right=.98, bottom=.075, top=.93)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


# ==========================================================================
#  ANALISIS ARAH ANGIN (CIRCULAR STATISTICS)
#  wdir = arah angin DATANG (meteorologi). Transport = (wdir+180)%360.
# ==========================================================================
SECT8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def bearing_deg(lat1, lon1, lat2, lon2):
    """Bearing awal great-circle dari (lat1,lon1) -> (lat2,lon2), darjah 0-360."""
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _dt_hours(times):
    if len(times) < 2:
        return 3.0
    t = [np.datetime64(x.replace(" ", "T")) for x in times]
    d = np.diff(t) / np.timedelta64(1, "h")
    d = d[d > 0]
    return float(np.median(d)) if d.size else 3.0


def _sector8_index(deg):
    return (np.round((deg % 360.0) / 45.0).astype(int)) % 8


def _persistence(sector_seq, dt_hours, dominant=None):
    """Jam berturut-turut dalam sektor yang sama. sector_seq: array int atau nan."""
    runs = []; dom_runs = []
    cur = None; length = 0
    for s in sector_seq:
        if s is None or (isinstance(s, float) and math.isnan(s)):
            if length:
                runs.append(length)
                if cur == dominant:
                    dom_runs.append(length)
            cur = None; length = 0
            continue
        s = int(s)
        if s == cur:
            length += 1
        else:
            if length:
                runs.append(length)
                if cur == dominant:
                    dom_runs.append(length)
            cur = s; length = 1
    if length:
        runs.append(length)
        if cur == dominant:
            dom_runs.append(length)
    if not runs:
        return {"mean_hours": float("nan"), "max_hours": float("nan"),
                "dominant_max_hours": float("nan")}
    return {"mean_hours": float(np.mean(runs) * dt_hours),
            "max_hours": float(np.max(runs) * dt_hours),
            "dominant_max_hours": float(np.max(dom_runs) * dt_hours) if dom_runs else float("nan")}


def circular_stats(wdir, wspd=None, dt_hours=3.0, target_bearing=None):
    """Semua metrik arah angin untuk satu lokasi."""
    wdir = np.asarray(wdir, float)
    ok = np.isfinite(wdir)
    d = wdir[ok]
    n = d.size
    if n == 0:
        return None
    th = np.deg2rad(d)
    C = np.mean(np.cos(th)); Sx = np.mean(np.sin(th))
    R = float(math.hypot(C, Sx))
    mean_from = (math.degrees(math.atan2(Sx, C)) + 360.0) % 360.0
    circ_var = 1.0 - R
    circ_std = math.degrees(math.sqrt(-2.0 * math.log(R))) if R > 1e-12 else float("nan")

    # resultant berpemberat laju (flux) jika ada wspd
    R_speed = float("nan")
    if wspd is not None:
        w = np.asarray(wspd, float)[ok]
        wok = np.isfinite(w) & (w >= 0)
        if wok.any() and np.sum(w[wok]) > 0:
            Cw = np.sum(w[wok] * np.cos(th[wok])) / np.sum(w[wok])
            Sw = np.sum(w[wok] * np.sin(th[wok])) / np.sum(w[wok])
            R_speed = float(math.hypot(Cw, Sw))

    # frekuensi sektor (8 arah)
    idx = _sector8_index(d)
    freq = [float(100.0 * np.mean(idx == k)) for k in range(8)]
    dom = int(np.argmax(freq))
    sector_freq = {SECT8[k]: round(freq[k], 2) for k in range(8)}

    # persistence (guna urutan penuh, nan = putus)
    full_idx = np.full(wdir.size, np.nan)
    full_idx[ok] = _sector8_index(wdir[ok])
    persist = _persistence(full_idx, dt_hours, dominant=dom)

    # transport-alignment index (ke arah sasaran, cth Malaysia)
    tai = tai_flux = pct_toward = float("nan")
    if target_bearing is not None:
        transport = (d + 180.0) % 360.0
        align = np.cos(np.deg2rad(transport - target_bearing))
        tai = float(np.mean(align))
        pct_toward = float(100.0 * np.mean(align > 0))
        if wspd is not None:
            w = np.asarray(wspd, float)[ok]
            wok = np.isfinite(w) & (w >= 0)
            if wok.any() and np.sum(w[wok]) > 0:
                tai_flux = float(np.sum(w[wok] * align[wok]) / np.sum(w[wok]))

    mean_speed = float(np.nanmean(np.asarray(wspd, float))) if wspd is not None else float("nan")
    return {
        "n": int(n),
        "circular_mean_from_deg": round(mean_from, 2),
        "circular_mean_sector": SECT8[int(_sector8_index(np.array([mean_from]))[0])],
        "resultant_R": round(R, 4),
        "resultant_R_speed": round(R_speed, 4) if np.isfinite(R_speed) else float("nan"),
        "circular_variance": round(circ_var, 4),
        "circular_std_deg": round(circ_std, 2) if np.isfinite(circ_std) else float("nan"),
        "dominant_sector": SECT8[dom],
        "dominant_freq_pct": round(freq[dom], 2),
        "sector_freq_pct": sector_freq,
        "persistence_mean_hours": round(persist["mean_hours"], 2) if np.isfinite(persist["mean_hours"]) else float("nan"),
        "persistence_max_hours": round(persist["max_hours"], 2) if np.isfinite(persist["max_hours"]) else float("nan"),
        "persistence_dominant_max_hours": round(persist["dominant_max_hours"], 2) if np.isfinite(persist["dominant_max_hours"]) else float("nan"),
        "dt_hours": dt_hours,
        "transport_alignment_index": round(tai, 4) if np.isfinite(tai) else float("nan"),
        "transport_alignment_flux": round(tai_flux, 4) if np.isfinite(tai_flux) else float("nan"),
        "pct_time_toward_target": round(pct_toward, 2) if np.isfinite(pct_toward) else float("nan"),
        "mean_speed": round(mean_speed, 3) if np.isfinite(mean_speed) else float("nan"),
    }


def analyze_circular(times, wdir_by_loc, wspd_by_loc, names, coords,
                     target, var_label="10m Wind Direction", unit="degree",
                     domain=None):
    """Analisis arah angin (circular) untuk N lokasi + rujukan transport (target)."""
    dt = _dt_hours(times)
    tlat, tlon = target
    point = []
    for i, nm in enumerate(names):
        lat, lon = coords[i]
        tb = bearing_deg(lat, lon, tlat, tlon)
        cs = circular_stats(wdir_by_loc[i],
                            wspd_by_loc[i] if wspd_by_loc else None,
                            dt_hours=dt, target_bearing=tb)
        row = {"location": nm, "lat": lat, "lon": lon,
               "bearing_to_target_deg": round(tb, 2)}
        row.update(cs or {})
        point.append(row)
    return {"circular": True,
            "meta": {"variable": var_label, "unit": unit,
                     "n_locations": len(names), "n_times": len(times),
                     "dt_hours": dt,
                     "period": [times[0], times[-1]] if times else [],
                     "target_latlon": [tlat, tlon], "sectors": 8},
            "point": point, "domain": domain}


def circular_to_csv(res):
    out = io.StringIO()
    m = res["meta"]
    out.write("# Wind Direction (Circular) Analysis Report\n")
    out.write(f"# Variable,{m['variable']} ({m['unit']})\n")
    out.write(f"# Period,{m['period'][0] if m['period'] else ''} .. {m['period'][1] if m['period'] else ''}\n")
    out.write(f"# dt_hours,{m['dt_hours']},n_times,{m['n_times']}\n")
    out.write(f"# transport_target_lat,{m['target_latlon'][0]},transport_target_lon,{m['target_latlon'][1]}\n\n")
    out.write(f"# outliers_removed,{m.get('outliers_removed', 0)}\n")
    if m.get("outliers_by_location"):
        out.write("# outliers_by_location," + "; ".join(
            f"{k}={v}" for k, v in m["outliers_by_location"].items()) + "\n\n")

    out.write("## Circular metrics (per lokasi)\n")
    cols = ["location", "lat", "lon", "n", "bearing_to_target_deg",
            "circular_mean_from_deg", "circular_mean_sector", "resultant_R",
            "resultant_R_speed", "circular_variance", "circular_std_deg",
            "dominant_sector", "dominant_freq_pct",
            "persistence_mean_hours", "persistence_max_hours",
            "persistence_dominant_max_hours",
            "transport_alignment_index", "transport_alignment_flux",
            "pct_time_toward_target", "mean_speed"]
    out.write(",".join(cols) + "\n")
    for r in res["point"]:
        out.write(",".join(_fmt(r.get(c)) for c in cols) + "\n")

    out.write("\n## Sector frequency (% masa)\n")
    out.write("location," + ",".join(SECT8) + "\n")
    for r in res["point"]:
        sf = r.get("sector_freq_pct", {})
        out.write(r["location"] + "," + ",".join(_fmt(sf.get(s)) for s in SECT8) + "\n")

    if res.get("domain"):
        dm = res["domain"]
        out.write("\n## Domain (grid) - arah purata circular\n")
        out.write(f"circular_mean_from_deg,{_fmt(dm.get('mean_from'))}\n")
        out.write(f"resultant_R,{_fmt(dm.get('R'))}\n")
        out.write(f"n_samples,{_fmt(dm.get('n'))}\n")
    return out.getvalue()


def _draw_windrose_circ(ax, wdir, wspd, title):
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    wdir = np.asarray(wdir, float); wspd = np.asarray(wspd, float)
    ok = np.isfinite(wdir) & np.isfinite(wspd)
    if not ok.any():
        ax.text(0.5, 0.5, "Tiada data", transform=ax.transAxes, ha="center"); return
    d = wdir[ok]; s = wspd[ok]
    mx = max(2.0, float(np.nanmax(s)))
    base = np.array([0, 2, 4, 6, 8, 10, 15, 20, 30], float)
    bins = base[base < mx]; bins = np.append(bins, [mx + 0.001])
    if len(bins) < 3:
        bins = np.array([0, mx / 2, mx + 0.001])
    edges = np.linspace(0, 360, 17)
    counts = np.zeros((len(bins) - 1, len(edges) - 1))
    for k in range(len(bins) - 1):
        msk = (s >= bins[k]) & (s < bins[k + 1])
        h, _ = np.histogram(d[msk] % 360.0, bins=edges); counts[k] = h
    tot = counts.sum()
    if tot > 0:
        counts = counts / tot * 100.0
    theta = np.deg2rad((edges[:-1] + edges[1:]) / 2.0)
    width = np.deg2rad(360.0 / 16) * 0.92
    bottom = np.zeros(len(theta))
    colors = plt.cm.viridis(np.linspace(0.18, 0.92, counts.shape[0]))
    for k in range(counts.shape[0]):
        ax.bar(theta, counts[k], width=width, bottom=bottom, color=colors[k],
               edgecolor="white", linewidth=0.4, label=f"{bins[k]:.0f}-{bins[k+1]:.0f}")
        bottom += counts[k]
    ax.set_title(title, fontsize=9)


def circular_figure(res, times, wdir_by_loc, wspd_by_loc, names):
    n = len(names)
    fig = plt.figure(figsize=(5.2 * min(n, 3), 5.2 * (1 + (n - 1) // 3) + 4))
    rows_rose = (n + 2) // 3
    gs = fig.add_gridspec(rows_rose + 1, 3, height_ratios=[1] * rows_rose + [1.1])
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[i // 3, i % 3], projection="polar")
        r = res["point"][i]
        ttl = (f"{nm}\nMean {r['circular_mean_from_deg']:.0f}deg ({r['circular_mean_sector']}), "
               f"R={r['resultant_R']:.2f}\nDominan {r['dominant_sector']} "
               f"{r['dominant_freq_pct']:.0f}%, TAI={r['transport_alignment_index']:.2f}")
        _draw_windrose_circ(ax, wdir_by_loc[i], wspd_by_loc[i], ttl)
        if i == 0:
            ax.legend(title="m/s", loc="upper right", bbox_to_anchor=(1.32, 1.15), fontsize=6)
    # bar chart frekuensi sektor
    axb = fig.add_subplot(gs[rows_rose, :])
    x = np.arange(8); w = 0.8 / max(1, n)
    for i, nm in enumerate(names):
        sf = res["point"][i]["sector_freq_pct"]
        axb.bar(x + i * w, [sf[s] for s in SECT8], width=w, label=nm)
    axb.set_xticks(x + 0.4 - w / 2); axb.set_xticklabels(SECT8)
    axb.set_ylabel("% masa"); axb.set_title("Frekuensi sektor arah (8 arah)")
    axb.grid(True, axis="y", alpha=0.3); axb.legend(fontsize=8)
    fig.suptitle("Wind Direction (Circular) Analysis - "
                 + ", ".join(names), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
