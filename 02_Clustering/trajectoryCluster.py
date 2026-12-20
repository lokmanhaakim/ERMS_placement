# -*- coding: utf-8 -*-
"""
trajectoryCluster.py
====================
Cluster HYSPLIT trajectories (all from one source, launched every N hours).

  * HYSPLIT Standard delegates clustering to NOAA cluster.exe/cluslist.exe.
  * Alternatives: aligned-coordinate K-means, average-linkage hierarchical,
    and PAM K-medoids with discrete Frechet curve distance.
  * Every method is evaluated with the same aligned-age RMS great-circle
    distance (silhouette, Dunn, within/between distance and separation ratio).
  * Colour each cluster differently on a plan-view map + cluster-mean trajectory.
  * Per-cluster parallelism (alignment) + consistency (ensemble) metrics.

Depends on trajectoryHysplit for ensemble_consistency + coastline drawing.
"""

import io
import math
import os
import subprocess
import threading
import warnings
from contextlib import contextmanager
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import trajectoryHysplit as TH


CLUSTER_METHODS = {
    "hysplit": "HYSPLIT Standard (NOAA executable)",
    "hysplit_raw": "HYSPLIT raw",
    "kmeans": "K-means (aligned trajectory coordinates)",
    "hierarchical": "Hierarchical average-linkage (trajectory RMS distance)",
    "kmedoids_frechet": "K-medoids (discrete Frechet distance)",
}

_HYSPLIT_CLUSTER_LOCK = threading.Lock()


# --------------------------------------------------------------------------
def _feature_matrix(rows_by_traj):
    """Bina matriks ciri (n_traj x 2L) dari lat/lon sepanjang umur.
    Trajektori dipotong ke panjang minimum yang sama."""
    ids = sorted(rows_by_traj)
    seqs = {t: sorted(rows_by_traj[t], key=lambda r: abs(r["age_h"])) for t in ids}
    if not ids:
        raise ValueError("No valid trajectories were supplied for clustering.")
    L = min(len(seqs[t]) for t in ids)
    if L < 2:
        raise ValueError("Each trajectory needs at least two valid points for clustering.")
    X = []
    for t in ids:
        s = seqs[t][:L]
        vec = []
        for r in s:
            vec += [r["latitude"], r["longitude"]]
        X.append(vec)
    X = np.array(X, float)
    if not np.isfinite(X).all():
        raise ValueError("Trajectory coordinates contain NaN or infinite values.")
    return ids, X, L


def _trajectory_arrays(rows_by_traj):
    ids, X, length = _feature_matrix(rows_by_traj)
    return ids, X.reshape(len(ids), length, 2), length


def _local_xy_trajectories(rows_by_traj):
    """Aligned trajectories in a local kilometre plane for non-HYSPLIT methods."""
    ids, ll, length = _trajectory_arrays(rows_by_traj)
    lat0 = float(np.mean(ll[:, 0, 0])); lon0 = float(np.mean(ll[:, 0, 1]))
    y = (ll[:, :, 0] - lat0) * 111.195
    x = (ll[:, :, 1] - lon0) * 111.195 * math.cos(math.radians(lat0))
    return ids, np.stack((x, y), axis=2), length


def _aligned_rms_distance(rows_by_traj):
    """Common validation distance: RMS great-circle separation at matching ages."""
    ids, ll, _ = _trajectory_arrays(rows_by_traj)
    n = len(ids); dist = np.zeros((n, n), dtype=float)
    lat = np.deg2rad(ll[:, :, 0]); lon = np.deg2rad(ll[:, :, 1])
    for i in range(n - 1):
        dlat = lat[i + 1:] - lat[i]
        dlon = lon[i + 1:] - lon[i]
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[i]) * np.cos(lat[i + 1:]) * np.sin(dlon / 2.0) ** 2
        km = 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        values = np.sqrt(np.mean(km * km, axis=1))
        dist[i, i + 1:] = values; dist[i + 1:, i] = values
    return ids, dist


def _distance_quality(distance, labels):
    """Method-independent cluster metrics based on one common distance matrix."""
    D = np.asarray(distance, float); lab = np.asarray(labels, int)
    active = lab > 0; groups = sorted(set(lab[active]))
    within = []; between = []; silhouettes = []
    max_diameter = 0.0; min_separation = float("inf")
    for g in groups:
        idx = np.where(lab == g)[0]
        if len(idx) > 1:
            block = D[np.ix_(idx, idx)]
            vals = block[np.triu_indices(len(idx), 1)]
            within.extend(vals.tolist())
            if vals.size:
                max_diameter = max(max_diameter, float(np.max(vals)))
    for ai, ga in enumerate(groups):
        ia = np.where(lab == ga)[0]
        for gb in groups[ai + 1:]:
            ib = np.where(lab == gb)[0]
            vals = D[np.ix_(ia, ib)].ravel()
            between.extend(vals.tolist())
            if vals.size:
                min_separation = min(min_separation, float(np.min(vals)))
    if len(groups) >= 2:
        for i in np.where(active)[0]:
            same = np.where((lab == lab[i]) & (np.arange(len(lab)) != i))[0]
            a = float(np.mean(D[i, same])) if len(same) else 0.0
            b = min(float(np.mean(D[i, np.where(lab == g)[0]]))
                    for g in groups if g != lab[i])
            silhouettes.append((b - a) / max(a, b, 1e-12) if len(same) else 0.0)
    mean_within = float(np.mean(within)) if within else 0.0
    mean_between = float(np.mean(between)) if between else float("nan")
    dunn = (min_separation / max_diameter
            if np.isfinite(min_separation) and max_diameter > 0 else float("nan"))
    return {
        "silhouette": round(float(np.mean(silhouettes)), 4) if silhouettes else None,
        "dunn_index": round(float(dunn), 4) if np.isfinite(dunn) else None,
        "within_mean_km": round(mean_within, 3),
        "between_mean_km": round(mean_between, 3) if np.isfinite(mean_between) else None,
        "separation_ratio": round(mean_between / mean_within, 4)
                            if np.isfinite(mean_between) and mean_within > 0 else None,
        "n_clusters": len(groups),
        "noise_fraction": round(float(np.mean(~active)), 4),
        "metric_basis": "aligned-age RMS great-circle trajectory distance (km)",
    }


def _assemble_result(rows_by_traj, ids, label_values, method, *, curve=None,
                     pct_change=None, validation_curve=None, candidates=None,
                     selection_rule="", method_distance="",
                     quality_distance=None, quality_indices=None):
    label_values = np.asarray(label_values, int)
    positive = sorted(set(label_values[label_values > 0]))
    remap = {old: i + 1 for i, old in enumerate(positive)}
    label_values = np.array([remap.get(v, 0) for v in label_values], int)
    labels = {ids[i]: int(label_values[i]) for i in range(len(ids))}
    clusters = {}
    for tid in ids:
        clusters.setdefault(labels[tid], []).append(tid)
    per = []
    for cid in sorted(clusters):
        member_ids = clusters[cid]
        # Pairwise ensemble metrics are quadratic. A deterministic sample keeps
        # large imports responsive while membership/counts still use all data.
        if len(member_ids) > 300:
            take = np.linspace(0, len(member_ids) - 1, 300).round().astype(int)
            metric_ids = [member_ids[i] for i in take]
        else:
            metric_ids = member_ids
        sub = {t: rows_by_traj[t] for t in metric_ids}
        ens = TH.ensemble_consistency(sub) if len(sub) >= 2 else {
            "ensemble_consistency": float("nan"),
            "mean_pairwise_alignment": float("nan"),
            "interpretation": "single trajectory"}
        per.append({"cluster": cid, "n": len(member_ids), "members": member_ids,
                    "metric_sample_n": len(metric_ids),
                    "consistency": ens.get("ensemble_consistency"),
                    "alignment": ens.get("mean_pairwise_alignment"),
                    "interpretation": ens.get("interpretation")})
    if quality_distance is None:
        if len(ids) > 800:
            quality_indices = np.linspace(0, len(ids) - 1, 800).round().astype(int)
            quality_rows = {ids[i]: rows_by_traj[ids[i]] for i in quality_indices}
        else:
            quality_indices = np.arange(len(ids), dtype=int)
            quality_rows = rows_by_traj
        _, quality_distance = _aligned_rms_distance(quality_rows)
    elif quality_indices is None:
        quality_indices = np.arange(len(ids), dtype=int)
    quality_indices = np.asarray(quality_indices, dtype=int)
    quality = _distance_quality(quality_distance, label_values[quality_indices])
    quality["evaluated_trajectories"] = int(len(quality_indices))
    quality["sampled"] = bool(len(quality_indices) < len(ids))
    return {
        "n_traj": len(ids), "best_k": len(positive), "curve": curve or [],
        "pct_change": pct_change or [], "validation_curve": validation_curve or [],
        "labels": labels, "clusters": per, "quality": quality,
        "method": method, "method_name": CLUSTER_METHODS.get(method, method),
        "method_distance": method_distance, "selection_rule": selection_rule,
        "candidate_k": candidates or [],
    }


def _select_k(labeler, validation_distance, kmax, fixed_k=0,
              validation_indices=None):
    n = len(validation_distance)
    if fixed_k:
        k = max(2, min(int(fixed_k), n))
        labels = np.asarray(labeler(k), int)
        qlabels = labels[np.asarray(validation_indices, int)] \
            if validation_indices is not None else labels
        q = _distance_quality(validation_distance, qlabels)
        return k, labels, [{"k": k, "silhouette": q["silhouette"],
                            "within_mean_km": q["within_mean_km"]}]
    best = None; records = []
    for k in range(2, min(max(2, int(kmax)), n - 1) + 1):
        labels = np.asarray(labeler(k), int)
        qlabels = labels[np.asarray(validation_indices, int)] \
            if validation_indices is not None else labels
        q = _distance_quality(validation_distance, qlabels)
        score = q["silhouette"] if q["silhouette"] is not None else -1.0
        records.append({"k": k, "silhouette": q["silhouette"],
                        "within_mean_km": q["within_mean_km"]})
        if best is None or score > best[0] + 1e-12:
            best = (score, k, labels)
    if best is None:
        labels = np.arange(n, dtype=int) % min(2, n) + 1
        return min(2, n), labels, []
    return best[1], best[2], records


def _discrete_frechet(a, b):
    na, nb = len(a), len(b); ca = np.full((na, nb), np.inf, dtype=float)
    for i in range(na):
        for j in range(nb):
            d = float(np.hypot(*(a[i] - b[j])))
            if i == 0 and j == 0:
                ca[i, j] = d
            elif i == 0:
                ca[i, j] = max(ca[i, j - 1], d)
            elif j == 0:
                ca[i, j] = max(ca[i - 1, j], d)
            else:
                ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d)
    return float(ca[-1, -1])


def _frechet_matrix(xy, max_points=37):
    if xy.shape[1] > max_points:
        take = np.linspace(0, xy.shape[1] - 1, max_points).round().astype(int)
        xy = xy[:, take, :]
    n = len(xy); D = np.zeros((n, n), float)
    for i in range(n - 1):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = _discrete_frechet(xy[i], xy[j])
    return D


def _pam_labels(distance, k, max_iter=100):
    D = np.asarray(distance, float); n = len(D); k = min(max(1, int(k)), n)
    medoids = [int(np.argmin(np.sum(D, axis=1)))]
    while len(medoids) < k:
        nearest = np.min(D[:, medoids], axis=1); nearest[medoids] = -1.0
        medoids.append(int(np.argmax(nearest)))
    medoids = np.array(medoids, int)
    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        updated = medoids.copy()
        for c in range(k):
            members = np.where(labels == c)[0]
            if len(members):
                updated[c] = members[int(np.argmin(np.sum(D[np.ix_(members, members)], axis=1)))]
        if np.array_equal(updated, medoids):
            break
        medoids = updated
    return np.argmin(D[:, medoids], axis=1) + 1


def cluster_trajectories_method(rows_by_traj, method="kmeans", kmax=8, final_k=0):
    """Alternative whole-trajectory methods; HYSPLIT official is handled separately."""
    ids, xy, _ = _local_xy_trajectories(rows_by_traj)
    if len(ids) < 3:
        return {"error": "At least 3 full-length trajectories are required."}
    if method == "kmeans" and len(ids) > 800:
        quality_indices = np.linspace(0, len(ids) - 1, 800).round().astype(int)
        sample_rows = {ids[i]: rows_by_traj[ids[i]] for i in quality_indices}
        _, common_distance = _aligned_rms_distance(sample_rows)
    else:
        quality_indices = None
        _, common_distance = _aligned_rms_distance(rows_by_traj)
    if method == "kmeans":
        try:
            # Prevent joblib from launching an extra Windows core-detection
            # subprocess; clustering itself is already thread-limited below.
            # A value below the logical count makes loky respect the cap before
            # it tries the removed Windows `wmic` command for physical cores.
            logical_cores = max(1, os.cpu_count() or 1)
            os.environ.setdefault("LOKY_MAX_CPU_COUNT",
                                  str(max(1, logical_cores - 1)))
            from sklearn.cluster import KMeans, MiniBatchKMeans
            from threadpoolctl import threadpool_limits
        except ImportError as exc:
            return {"error": f"K-means requires scikit-learn: {exc}"}
        X = xy.reshape(len(ids), -1)
        def labeler(k):
            # Limit BLAS/OpenMP here: it avoids severe Windows over-subscription
            # while preserving deterministic labels through random_state.
            with threadpool_limits(limits=1):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="Could not find the number of physical cores.*")
                    if len(ids) > 3000:
                        return MiniBatchKMeans(n_clusters=k, n_init=5, batch_size=1024,
                                               random_state=42).fit_predict(X) + 1
                    return KMeans(n_clusters=k, n_init=10,
                                  random_state=42).fit_predict(X) + 1
        _, labels, validation = _select_k(labeler, common_distance, kmax, final_k,
                                          validation_indices=quality_indices)
        result = _assemble_result(
            rows_by_traj, ids, labels, method, validation_curve=validation,
            curve=[(r["k"], r["within_mean_km"]) for r in validation],
            selection_rule=("user-selected k" if final_k else "maximum common-distance silhouette"),
            method_distance="Euclidean distance on aligned local-km trajectory coordinates",
            quality_distance=common_distance, quality_indices=quality_indices)
    elif method == "hierarchical":
        try:
            from sklearn.cluster import AgglomerativeClustering
        except ImportError as exc:
            return {"error": f"Hierarchical clustering requires scikit-learn: {exc}"}
        def labeler(k):
            return AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                           linkage="average").fit_predict(common_distance) + 1
        _, labels, validation = _select_k(labeler, common_distance, kmax, final_k)
        result = _assemble_result(
            rows_by_traj, ids, labels, method, validation_curve=validation,
            curve=[(r["k"], r["within_mean_km"]) for r in validation],
            selection_rule=("user-selected k" if final_k else "maximum common-distance silhouette"),
            method_distance="average linkage on aligned-age RMS great-circle distance",
            quality_distance=common_distance)
    elif method == "kmedoids_frechet":
        frechet = _frechet_matrix(xy)
        labeler = lambda k: _pam_labels(frechet, k)
        _, labels, validation = _select_k(labeler, common_distance, kmax, final_k)
        result = _assemble_result(
            rows_by_traj, ids, labels, method, validation_curve=validation,
            curve=[(r["k"], r["within_mean_km"]) for r in validation],
            selection_rule=("user-selected k" if final_k else "maximum common-distance silhouette"),
            method_distance="PAM k-medoids on downsampled discrete Frechet distance",
            quality_distance=common_distance)
    else:
        return {"error": f"Unknown clustering method: {method}"}
    return result


def _hysplit_break_candidates(pct_change, criterion=30.0):
    """Match clusend: k before a relative jump in successive DELPCT values."""
    ordered = sorted(((int(k), float(v)) for k, v in pct_change), reverse=True)
    out = []
    for (k0, p0), (k1, p1) in zip(ordered[:-1], ordered[1:]):
        if k1 != k0 - 1 or p0 <= 0:
            continue
        jump = 100.0 * (p1 - p0) / p0
        if jump >= float(criterion) and 3 <= k0 <= 20:
            out.append({"k": k0, "break_pct": round(jump, 2)})
    return out


def _select_hysplit_cluster_count(candidates, final_k, n_trajectories,
                                  criterion, max_clusters=8):
    """Select an official NOAA solution without exceeding ``max_clusters``.

    DELPCT candidates are already ordered from the earlier/high-k break toward
    later/lower-k breaks. If the first break is above the cap, use the next
    documented break that lies within 2..max_clusters.
    """
    allowed_max = max(2, min(int(max_clusters), int(n_trajectories) - 1))
    eligible = [row for row in (candidates or [])
                if 2 <= int(row.get("k", 0)) <= allowed_max]
    if final_k:
        requested = int(final_k)
        chosen = max(2, min(requested, allowed_max))
        selection = ("user-selected NOAA final cluster count"
                     if requested == chosen else
                     f"user final k={requested} capped at maximum k={allowed_max}")
    elif eligible:
        chosen = int(eligible[0]["k"])
        skipped = [row for row in (candidates or [])
                   if int(row.get("k", 0)) > allowed_max]
        selection = (f"next NOAA {criterion:.0f}% DELPCT break within maximum "
                     f"k={allowed_max}; skipped {len(skipped)} higher-k break(s)"
                     if skipped else
                     f"first NOAA {criterion:.0f}% DELPCT break within maximum k={allowed_max}")
    elif candidates:
        chosen = allowed_max
        selection = (f"fallback k={allowed_max}: all NOAA {criterion:.0f}% DELPCT "
                     "break candidates exceeded the maximum")
    else:
        chosen = min(3, allowed_max)
        selection = (f"fallback k={chosen}: no 30% or 20% DELPCT break; "
                     f"maximum k={allowed_max}")
    return chosen, selection, eligible, allowed_max


@contextmanager
def _official_cluster_workdir(parent):
    """Reusable work folder; remove only known HYSPLIT-generated files."""
    work = os.path.join(parent, "_hysplit_standard_work")
    os.makedirs(work, exist_ok=True)
    generated = ("INFILE", "CCONTROL", "CLUSTER", "CLUSTERno", "CMESSAGE",
                 "DELPCT", "TCLUS", "TNOCLUS", "CLUSLIST")
    for name in generated:
        path = os.path.join(work, name)
        if os.path.isfile(path):
            try: os.remove(path)
            except OSError: pass
    try:
        yield work
    finally:
        for name in generated:
            path = os.path.join(work, name)
            if os.path.isfile(path):
                try: os.remove(path)
                except OSError: pass


def cluster_hysplit_official(rows_by_traj, tdump_by_id, run_hours, exec_dir,
                             work_parent, final_k=0, timeout=1800):
    """Run NOAA cluster.exe + cluslist.exe using the documented standard workflow."""
    ids = sorted(rows_by_traj); n = len(ids)
    if n < 16:
        return {"error": "HYSPLIT Standard requires at least 16 full-length trajectories. "
                         "Generate a longer date range or choose another clustering method."}
    cluster_exe = os.path.join(exec_dir, "cluster.exe")
    cluslist_exe = os.path.join(exec_dir, "cluslist.exe")
    if not os.path.exists(cluster_exe) or not os.path.exists(cluslist_exe):
        return {"error": "Official HYSPLIT cluster.exe/cluslist.exe not found."}
    paths = []
    for tid in ids:
        path = os.path.abspath(tdump_by_id.get(tid, ""))
        if not path or not os.path.exists(path):
            return {"error": f"Official HYSPLIT input tdump missing for trajectory {tid}."}
        if " " in path:
            return {"error": "Official HYSPLIT cluster.exe does not accept spaces in tdump paths."}
        paths.append(path.replace("\\", "/"))
    os.makedirs(work_parent, exist_ok=True)
    # cluster.exe uses fixed INFILE/CCONTROL/output names.  Serialise this small
    # critical section so two dashboard requests cannot mix their memberships.
    with _HYSPLIT_CLUSTER_LOCK, _official_cluster_workdir(work_parent) as work:
        with open(os.path.join(work, "INFILE"), "w", encoding="ascii", newline="\n") as f:
            f.write("\n".join(paths) + "\n")
        outdir = work.replace("\\", "/") + "/"
        with open(os.path.join(work, "CCONTROL"), "w", encoding="ascii", newline="\n") as f:
            # NOAA documented inputs: hours, endpoint interval, trajectory skip,
            # output directory, automatic map projection.
            f.write(f"{abs(int(run_hours))}\n1\n1\n{outdir}\n0\n")
        proc = subprocess.run([cluster_exe], cwd=work, capture_output=True, text=True,
                              timeout=int(timeout))
        delpct_path = os.path.join(work, "DELPCT")
        cluster_path = os.path.join(work, "CLUSTER")
        if proc.returncode != 0 or not os.path.exists(delpct_path) or not os.path.exists(cluster_path):
            log = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-3000:]
            return {"error": "Official HYSPLIT cluster.exe failed.", "log": log}
        pct_change = []
        with open(delpct_path, "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) >= 3:
                    try: pct_change.append((int(p[1]), float(p[2])))
                    except ValueError: pass
        candidates = _hysplit_break_candidates(pct_change, 30.0)
        criterion = 30.0
        if not candidates:
            candidates = _hysplit_break_candidates(pct_change, 20.0); criterion = 20.0
        chosen, selection, eligible_candidates, allowed_max = \
            _select_hysplit_cluster_count(candidates, final_k, n, criterion,
                                          max_clusters=8)
        cluslist_path = os.path.join(work, "CLUSLIST")
        listed = subprocess.run([cluslist_exe, "-iCLUSTER", f"-n{chosen}", "-oCLUSLIST"],
                                cwd=work, capture_output=True, text=True, timeout=120)
        if listed.returncode != 0 or not os.path.exists(cluslist_path):
            return {"error": "Official HYSPLIT cluslist.exe failed.",
                    "log": ((listed.stdout or "") + (listed.stderr or ""))[-2000:]}
        labels_by_index = {}
        with open(cluslist_path, "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) >= 7:
                    try: labels_by_index[int(p[6])] = int(p[0])
                    except ValueError: pass
        if len(labels_by_index) != n:
            return {"error": f"HYSPLIT CLUSLIST returned {len(labels_by_index)} of {n} members."}
        labels = [labels_by_index[i + 1] for i in range(n)]
        result = _assemble_result(
            rows_by_traj, ids, labels, "hysplit", pct_change=pct_change,
            candidates=candidates, selection_rule=selection,
            method_distance="NOAA projected endpoint SPVAR/TSV; latitude/longitude only")
        result["best_k"] = chosen
        result["official_hysplit"] = True
        result["candidate_criterion_pct"] = criterion
        result["eligible_candidate_k"] = eligible_candidates
        result["maximum_clusters"] = allowed_max
        result["hysplit_warning"] = ("NOAA recommends at least 30 trajectories."
                                     if n < 30 else None)
        return result


def _ward(X):
    """Agglomerative clustering (kaedah HYSPLIT / Ward): mula setiap trajektori =
    satu kluster, gabung pasangan dengan PENINGKATAN spatial variance (dTSV)
    minimum, sehingga K=1. Guna pengemaskinian Lance-Williams (O(N^2)).
    Pulangkan: senarai merges [(a,b)], kos setiap merge (dTSV), N."""
    N = X.shape[0]
    sq = np.einsum("ij,ij->i", X, X)
    D2 = sq[:, None] + sq[None, :] - 2.0 * X.dot(X.T)
    np.maximum(D2, 0.0, out=D2)
    Delta = 0.5 * D2                      # dTSV untuk pasangan singleton
    np.fill_diagonal(Delta, np.inf)
    size = np.ones(N)
    alive = np.ones(N, bool)
    nn = np.argmin(Delta, axis=1)
    nnd = Delta[np.arange(N), nn]
    merges = []; costs = []
    # A stale nearest-neighbour can occur after a cluster is merged.  That retry
    # must not consume one of the N-1 merge iterations; otherwise `costs` is short
    # and construction of the TSV curve later fails intermittently.
    while len(merges) < N - 1:
        cand = np.where(alive, nnd, np.inf)
        a = int(np.argmin(cand))
        b = int(nn[a])
        if (not alive[b]) or b == a:
            row = np.where(alive, Delta[a], np.inf); row[a] = np.inf
            nn[a] = int(np.argmin(row)); nnd[a] = row[nn[a]]
            continue
        cost = float(Delta[a, b])
        merges.append((a, b)); costs.append(cost)
        na, nb = size[a], size[b]
        cs = np.where(alive)[0]
        cs = cs[(cs != a) & (cs != b)]
        nc = size[cs]
        Delta[a, cs] = ((na + nc) * Delta[a, cs] + (nb + nc) * Delta[b, cs]
                        - nc * cost) / (na + nb + nc)
        Delta[cs, a] = Delta[a, cs]
        size[a] = na + nb
        alive[b] = False
        Delta[b, :] = np.inf; Delta[:, b] = np.inf
        row = np.where(alive, Delta[a], np.inf); row[a] = np.inf
        nn[a] = int(np.argmin(row)); nnd[a] = row[nn[a]]
        aff = np.where(alive & ((nn == a) | (nn == b)))[0]
        for c in aff:
            if c == a:
                continue
            row = np.where(alive, Delta[c], np.inf); row[c] = np.inf
            nn[c] = int(np.argmin(row)); nnd[c] = row[nn[c]]
    return merges, costs, N


def _labels_at(merges, N, K):
    """Bina label kluster (1..K) dengan main semula (N-K) merge pertama."""
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for (a, b) in merges[:N - K]:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    roots = {}; labels = {}; cid = 0
    for i in range(N):
        r = find(i)
        if r not in roots:
            cid += 1; roots[r] = cid
        labels[i] = roots[r]
    return labels


def cluster_trajectories(rows_by_traj, kmax=10):
    """Original dashboard Ward-like implementation, retained as HYSPLIT raw."""
    ids, X, L = _feature_matrix(rows_by_traj)
    n = len(ids)
    if n < 2:
        return {"error": "Perlu >= 2 trajektori untuk clustering."}
    merges, costs, N = _ward(X)
    # TSV(K) = jumlah kos (N-K) merge pertama  (TSV(N)=0)
    tsv = {N: 0.0}
    for m in range(1, N):
        tsv[N - m] = tsv[N - m + 1] + costs[m - 1]
    kmax = min(kmax, N)
    # kos untuk turun dari K -> K-1  =  costs[N-K]
    cost_k = {K: costs[N - K] for K in range(2, N + 1) if 0 <= N - K < len(costs)}
    # %dTSV bila turun K -> K-1  (relatif kepada TSV(K-1))
    pct_change = []
    for K in range(2, kmax + 1):
        base = tsv.get(K - 1, 0.0)
        pc = round(100.0 * cost_k[K] / base, 2) if (K in cost_k and base > 0) else 0.0
        pct_change.append((K, pc))
    # best_k: K sebelum LONJAKAN terbesar %dTSV (nisbah kos K vs K+1)
    best_k = 2
    cand = [K for K in range(2, kmax + 1) if K in cost_k]
    if cand:
        ratios = {}
        for K in cand:
            up = cost_k.get(K + 1)
            ratios[K] = (cost_k[K] / up) if (up and up > 0) else float("inf") if cost_k[K] > 0 else 1.0
        # elak inf (bila kos K+1 = 0); pilih nisbah terhingga maksimum
        finite = {K: r for K, r in ratios.items() if np.isfinite(r)}
        best_k = max(finite, key=lambda k: finite[k]) if finite else min(cand)
    labels_raw = _labels_at(merges, N, best_k)
    labels = {ids[i]: labels_raw[i] for i in range(n)}
    clusters = {}
    for t in ids:
        clusters.setdefault(labels[t], []).append(t)
    per = []
    for cid in sorted(clusters):
        sub = {t: rows_by_traj[t] for t in clusters[cid]}
        ens = TH.ensemble_consistency(sub) if len(sub) >= 2 else {
            "ensemble_consistency": float("nan"),
            "mean_pairwise_alignment": float("nan"),
            "interpretation": "single trajectory"}
        per.append({"cluster": cid, "n": len(sub), "members": clusters[cid],
                    "consistency": ens.get("ensemble_consistency"),
                    "alignment": ens.get("mean_pairwise_alignment"),
                    "interpretation": ens.get("interpretation")})
    curve = [(K, round(tsv[K], 4)) for K in range(1, kmax + 1) if K in tsv]
    _, common_distance = _aligned_rms_distance(rows_by_traj)
    label_values = np.array([labels[t] for t in ids], dtype=int)
    return {"n_traj": n, "best_k": best_k, "curve": curve,
            "pct_change": pct_change, "validation_curve": [],
            "labels": labels, "clusters": per,
            "quality": _distance_quality(common_distance, label_values),
            "method": "hysplit_raw", "method_name": CLUSTER_METHODS["hysplit_raw"],
            "method_distance": "Euclidean Ward merge cost on raw aligned latitude/longitude degrees",
            "selection_rule": "original custom maximum consecutive merge-cost ratio",
            "candidate_k": [], "official_hysplit": False}


def plot_clusters(rows_by_traj, result, base_dir=".", focus_cluster=None):
    """Plot all clusters, or one cluster and its mean/main trajectory line."""
    labels = result["labels"]
    fig = plt.figure(figsize=(10, 8))
    ax = TH._map_axes(fig)
    try:
        TH._draw_landsea(ax, base_dir)
    except Exception:
        pass
    cmap = plt.cm.tab10
    lat_all = []; lon_all = []
    by_cluster = {}
    eligible = {}
    for tid in sorted(rows_by_traj):
        cid = labels.get(tid, 1)
        if focus_cluster is None or cid == int(focus_cluster):
            eligible.setdefault(cid, []).append(tid)
    display_ids = set()
    per_cluster_budget = max(30, 400 // max(1, len(eligible)))
    for member_ids in eligible.values():
        if len(member_ids) <= per_cluster_budget:
            display_ids.update(member_ids)
        else:
            take = np.linspace(0, len(member_ids) - 1,
                               per_cluster_budget).round().astype(int)
            display_ids.update(member_ids[i] for i in take)
    for tid, seq in rows_by_traj.items():
        cid = labels.get(tid, 1)
        if focus_cluster is not None and cid != int(focus_cluster):
            continue
        by_cluster.setdefault(cid, [])
        s = sorted(seq, key=lambda r: abs(r["age_h"]))
        la = [r["latitude"] for r in s]; lo = [r["longitude"] for r in s]
        lat_all += la; lon_all += lo
        if tid in display_ids:
            ax.plot(lo, la, "-", color=cmap((cid - 1) % 10),
                    lw=0.9, alpha=0.55, zorder=3)
            ax.plot(lo[0], la[0], ".", color="black", ms=3, zorder=4)
        by_cluster[cid].append((np.array(la), np.array(lo)))
    # cluster-mean trajectory (thick)
    for cid, members in by_cluster.items():
        L = min(len(m[0]) for m in members)
        mla = np.mean([m[0][:L] for m in members], axis=0)
        mlo = np.mean([m[1][:L] for m in members], axis=0)
        mean_label = (f"Main cluster line (mean, n={len(members)})"
                      if focus_cluster is not None else
                      f"Cluster {cid} mean (n={len(members)})")
        ax.plot(mlo, mla, "-", color=cmap((cid - 1) % 10), lw=3.4, zorder=6,
                label=mean_label)
    if lon_all:
        mx = (max(lon_all) - min(lon_all)) * 0.08 + 0.5
        my = (max(lat_all) - min(lat_all)) * 0.08 + 0.5
        ax.set_xlim(min(lon_all) - mx, max(lon_all) + mx)
        ax.set_ylim(min(lat_all) - my, max(lat_all) + my)
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)")
    method_name = result.get("method_name", "HYSPLIT legacy Ward")
    if focus_cluster is None:
        title = (f"All trajectory clusters — {method_name} (k = {result['best_k']})\n"
                 f"thin = sampled members ({len(display_ids)} of {sum(map(len, eligible.values()))}), "
                 "thick = means from all trajectories")
    else:
        title = (f"Cluster {int(focus_cluster)} — {method_name}\n"
                 "thin = member trajectories, thick = main cluster line (mean)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    return _png(fig)


def plot_elbow(result):
    """HYSPLIT DELPCT curve or common silhouette curve for other methods."""
    best = result["best_k"]
    pc = result.get("pct_change", [])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    if result.get("method") == "hysplit" and pc:
        ks = [k for k, _ in pc]; vals = [v for _, v in pc]
        ax.plot(ks, vals, "-o", color="#8b1a3a", lw=2, ms=6)
        ax.set_ylabel("% change in TSV (merging K -> K-1)")
        for c in result.get("candidate_k", []):
            ax.axvline(c["k"], color="#c78f34", ls=":", lw=1.1, alpha=0.85)
        title = ("Official HYSPLIT DELPCT — NOAA cluster.exe\n"
                 "orange = candidate break; blue = selected final k")
    elif result.get("method") == "hysplit_raw":
        curve = result.get("curve", [])
        ax.plot([k for k, _ in curve], [v for _, v in curve], "-o",
                color="#8b1a3a", lw=2, ms=6)
        ax.set_ylabel("Raw-coordinate cumulative TSV")
        title = ("HYSPLIT raw — original dashboard Ward-like method\n"
                 "selected by custom consecutive merge-cost ratio")
    else:
        curve = result.get("validation_curve", [])
        ax.plot([c["k"] for c in curve],
                [np.nan if c.get("silhouette") is None else c["silhouette"] for c in curve],
                "-o", color="#8b1a3a", lw=2, ms=6)
        ax.set_ylabel("Common-distance silhouette (higher is better)")
        title = result.get("method_name", "Trajectory clustering") + "\ncommon validation metric"
    ax.axvline(best, color="#1f6f8b", ls="--", lw=1.8, label=f"selected k = {best}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    return _png(fig)


def clusters_to_csv(result):
    out = io.StringIO()
    out.write("# Trajectory clustering report\n")
    out.write(f"# method,{result.get('method_name','legacy')}\n")
    out.write(f"# n_trajectories,{result['n_traj']},selected_k,{result['best_k']}\n")
    out.write(f"# selection_rule,{result.get('selection_rule','')}\n")
    out.write(f"# method_distance,{result.get('method_distance','')}\n\n")
    q = result.get("quality", {})
    out.write("## Common validation metrics\nmetric,value\n")
    for key in ("silhouette", "dunn_index", "within_mean_km", "between_mean_km",
                "separation_ratio", "noise_fraction"):
        out.write(f"{key},{'' if q.get(key) is None else q.get(key)}\n")
    if result.get("pct_change") and result.get("method") == "hysplit":
        out.write("\n## Official HYSPLIT DELPCT\nk,pct_change_TSV\n")
        for k, pc in result["pct_change"]:
            out.write(f"{k},{pc:.5f}\n")
    elif result.get("pct_change") and result.get("method") == "hysplit_raw":
        out.write("\n## HYSPLIT raw custom TSV diagnostic\nk,pct_merge_cost_over_TSV\n")
        for k, pc in result["pct_change"]:
            out.write(f"{k},{pc:.5f}\n")
    if result.get("validation_curve"):
        out.write("\n## Common validation curve\nk,silhouette,within_mean_km\n")
        for row in result["validation_curve"]:
            out.write(f"{row['k']},{row.get('silhouette','')},{row.get('within_mean_km','')}\n")
    out.write("\n## Per-cluster metrics\n")
    out.write("cluster,n_members,consistency,mean_alignment,interpretation,members\n")
    for c in result["clusters"]:
        cons = "" if c["consistency"] is None or c["consistency"] != c["consistency"] else f"{c['consistency']:.4f}"
        al = "" if c["alignment"] is None or c["alignment"] != c["alignment"] else f"{c['alignment']:.4f}"
        out.write(f"{c['cluster']},{c['n']},{cons},{al},{c['interpretation']},"
                  + ";".join(str(m) for m in c["members"]) + "\n")
    return out.getvalue()


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def plot_timeline(labels, starts, best_k):
    """Garis masa: masa mula setiap trajektori vs cluster (diwarnakan ikut cluster).
    labels = {tid: cluster}; starts = {tid: datetime}. Tunjuk masa mana ->
    cluster mana, dan corak temporal setiap kumpulan bentuk trajektori."""
    import matplotlib.dates as mdates
    tids = [t for t in sorted(labels) if t in starts]
    if not tids:
        fig, ax = plt.subplots(figsize=(11, 3))
        ax.text(0.5, 0.5, "No timeline data", ha="center"); return _png(fig)
    tids.sort(key=lambda t: starts[t])
    cmap = plt.cm.tab10
    fig, ax = plt.subplots(figsize=(12, 4.6))
    # Batch by cluster: a handful of matplotlib artists instead of thousands
    # of individual plot() calls for large imported campaigns.
    for c in range(1, best_k + 1):
        cluster_times = [starts[t] for t in tids if labels[t] == c]
        if not cluster_times:
            continue
        col = cmap((c - 1) % 10)
        ax.scatter(cluster_times, [c] * len(cluster_times), s=34, color=col,
                   edgecolors="white", linewidths=0.5, zorder=3)
        ax.vlines(cluster_times, 0.35, c, color=col, lw=0.5, alpha=0.28, zorder=1)
        ax.scatter(cluster_times, [0.35] * len(cluster_times), marker="|", s=80,
                   color=col, linewidths=1.4, zorder=2)
    ax.set_ylim(0.0, best_k + 0.6)
    ax.set_yticks(list(range(1, best_k + 1)))
    ax.set_yticklabels([f"Cluster {k}" for k in range(1, best_k + 1)])
    ax.set_xlabel("Trajectory start time (UTC)")
    ax.set_title("Cluster membership over time\n(colour = cluster; bottom strip = all start times)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.autofmt_xdate(rotation=30)
    # legend cluster
    handles = [plt.Line2D([0], [0], marker="o", color="w",
               markerfacecolor=cmap((k - 1) % 10), markersize=9, label=f"Cluster {k}")
               for k in range(1, best_k + 1)]
    ax.legend(handles=handles, fontsize=8, loc="upper right", ncol=min(best_k, 4))
    fig.tight_layout()
    return _png(fig)


def direction_summary(rows_by_traj, labels=None):
    """Klasifikasi setiap trajektori kepada 8 arah (bearing sumber -> hujung).
    Pulangkan kiraan + % setiap sektor, dan pecahan ikut cluster."""
    SECT = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    counts = {s: 0 for s in SECT}
    xtab = {s: {} for s in SECT}
    for tid, seq in rows_by_traj.items():
        bearing_info = endpoint_mean_transport_bearing(seq)
        if bearing_info["bearing_deg"] is None:
            continue
        br = float(bearing_info["bearing_deg"])
        sec = SECT[int(round(br / 45.0)) % 8]
        counts[sec] += 1
        c = (labels or {}).get(tid, 0)
        xtab[sec][c] = xtab[sec].get(c, 0) + 1
    n = sum(counts.values()) or 1
    clusters = sorted({(labels or {}).get(t, 0) for t in rows_by_traj})
    rows = [{"sector": s, "count": counts[s], "pct": round(100.0 * counts[s] / n, 1),
             "by_cluster": [xtab[s].get(c, 0) for c in clusters]} for s in SECT]
    dom = max(rows, key=lambda r: r["count"])
    return {"total": sum(counts.values()), "clusters": clusters,
            "sectors": rows, "dominant": dom["sector"]}


import math as _math


def _bearing(lat1, lon1, lat2, lon2):
    """Great-circle bearing (deg 0-360) dari titik 1 -> titik 2."""
    p1 = _math.radians(lat1); p2 = _math.radians(lat2); dl = _math.radians(lon2 - lon1)
    y = _math.sin(dl) * _math.cos(p2)
    x = _math.cos(p1) * _math.sin(p2) - _math.sin(p1) * _math.cos(p2) * _math.cos(dl)
    return (_math.degrees(_math.atan2(y, x)) + 360.0) % 360.0


def _haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres."""
    p1 = _math.radians(float(lat1)); p2 = _math.radians(float(lat2))
    dp = p2 - p1; dl = _math.radians(float(lon2) - float(lon1))
    h = (_math.sin(dp / 2.0) ** 2 + _math.cos(p1) * _math.cos(p2) *
         _math.sin(dl / 2.0) ** 2)
    return 6371.0088 * 2.0 * _math.asin(min(1.0, _math.sqrt(max(0.0, h))))


def _receptor_distance_km(lat, lon, receptor_bbox=None, cap_lat=None, cap_lon=None,
                          receptor_regions=None, receptor_geometry=None):
    """Shortest distance to real receptor polygons, bbox/capital as fallback."""
    if receptor_geometry is not None:
        try:
            from shapely.geometry import Point
            from shapely.ops import nearest_points
            point = Point(float(lon), float(lat))
            if receptor_geometry.covers(point):
                return 0.0
            nearest = nearest_points(point, receptor_geometry)[1]
            return _haversine_km(lat, lon, nearest.y, nearest.x)
        except Exception:
            pass
    if receptor_regions:
        latitude = float(lat); longitude = float(lon)
        cos_lat = max(abs(_math.cos(_math.radians(latitude))), 1e-4)
        best = float("inf")
        for region in receptor_regions:
            try:
                from districtAnalysis import point_in_district
                if point_in_district(longitude, latitude, region):
                    return 0.0
            except Exception:
                pass
            for ring in region.get("rings", []):
                points = np.asarray(ring, dtype=float)
                if len(points) < 2:
                    continue
                x = (points[:, 0] - longitude) * 111.320 * cos_lat
                y = (points[:, 1] - latitude) * 110.574
                starts = np.column_stack((x[:-1], y[:-1]))
                segments = np.column_stack((x[1:] - x[:-1], y[1:] - y[:-1]))
                denominator = np.sum(segments * segments, axis=1)
                projection = np.zeros(len(segments), dtype=float)
                np.divide(-np.sum(starts * segments, axis=1), denominator,
                          out=projection, where=denominator > 0)
                projection = np.clip(projection, 0.0, 1.0)
                nearest = starts + projection[:, None] * segments
                best = min(best, float(np.sqrt(
                    np.min(np.sum(nearest * nearest, axis=1)))))
        if _math.isfinite(best):
            return best
    if receptor_bbox and len(receptor_bbox) == 4:
        south, north, west, east = [float(v) for v in receptor_bbox]
        near_lat = min(max(float(lat), south), north)
        near_lon = min(max(float(lon), west), east)
        return _haversine_km(lat, lon, near_lat, near_lon)
    if cap_lat is not None and cap_lon is not None:
        return _haversine_km(lat, lon, cap_lat, cap_lon)
    return float("inf")


def endpoint_mean_transport_bearing(seq, tail_fraction=0.20,
                                    min_tail_points=3, max_tail_points=12):
    """Circular mean of source-to-point bearings over the trajectory's end tail.

    Only the final 20% of non-source points are used (minimum three and maximum
    twelve where available). Circular averaging avoids the 359°/1° wrap problem.
    """
    ordered = sorted((row for row in (seq or [])
                      if row.get("latitude") is not None and
                      row.get("longitude") is not None),
                     key=lambda row: abs(float(row.get("age_h", 0.0))))
    if len(ordered) < 2:
        return {"bearing_deg": None, "n_tail_points": 0,
                "tail_fraction": float(tail_fraction), "resultant_length": None}
    source = ordered[0]
    candidates = ordered[1:]
    requested = max(int(min_tail_points),
                    int(_math.ceil(len(candidates) * max(float(tail_fraction), 0.0))))
    n_tail = min(len(candidates), max(1, min(int(max_tail_points), requested)))
    tail = candidates[-n_tail:]
    bearings = []
    for row in tail:
        if _haversine_km(source["latitude"], source["longitude"],
                         row["latitude"], row["longitude"]) < 1.0e-3:
            continue
        bearings.append(_bearing(source["latitude"], source["longitude"],
                                 row["latitude"], row["longitude"]))
    if not bearings:
        return {"bearing_deg": None, "n_tail_points": 0,
                "tail_fraction": float(tail_fraction), "resultant_length": None}
    mean_sin = sum(_math.sin(_math.radians(value)) for value in bearings) / len(bearings)
    mean_cos = sum(_math.cos(_math.radians(value)) for value in bearings) / len(bearings)
    bearing = (_math.degrees(_math.atan2(mean_sin, mean_cos)) + 360.0) % 360.0
    resultant = _math.hypot(mean_sin, mean_cos)
    return {"bearing_deg": bearing, "n_tail_points": len(bearings),
            "tail_fraction": float(tail_fraction), "resultant_length": resultant}


def country_relevancy(rows_by_traj, starts, cap_lat=None, cap_lon=None,
                      thresh_deg=50.0, receptor_sector=None,
                      angular_buffer_deg=12.0, receptor_bbox=None,
                      distance_buffer_km=250.0, approach_buffer_km=300.0,
                      receptor_regions=None):
    """Relevancy includes a controlled endpoint-approach tolerance."""
    receptor_geometry = None
    if receptor_regions:
        try:
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            polygons = [Polygon(ring) for region in receptor_regions
                        for ring in region.get("rings", []) if len(ring) >= 3]
            receptor_geometry = unary_union(
                [polygon for polygon in polygons if polygon.is_valid and not polygon.is_empty])
        except Exception:
            receptor_geometry = None
    per = []; aligns = []; rel_starts = []
    for tid, seq in rows_by_traj.items():
        s = sorted(seq, key=lambda r: abs(r["age_h"]))
        if not s:
            continue
        a = s[0]
        bearing_info = endpoint_mean_transport_bearing(s)
        if bearing_info["bearing_deg"] is None:
            continue
        tb = float(bearing_info["bearing_deg"])
        if receptor_sector:
            cb = float(receptor_sector["center_deg"])
            region_half_width = float(receptor_sector["width_deg"]) / 2.0
            half_width = min(180.0, region_half_width + float(angular_buffer_deg))
        else:
            cb = _bearing(a["latitude"], a["longitude"], cap_lat, cap_lon)
            region_half_width = float(thresh_deg)
            half_width = min(180.0, region_half_width + float(angular_buffer_deg))
        diff = abs((tb - cb + 180.0) % 360.0 - 180.0)
        al = _math.cos(_math.radians(diff))
        directionally_aligned = diff <= half_width + 1e-9
        point_distances = [_receptor_distance_km(
            row["latitude"], row["longitude"], receptor_bbox, cap_lat, cap_lon,
            receptor_regions=receptor_regions, receptor_geometry=receptor_geometry)
            for row in s]
        nearest = min(point_distances) if point_distances else float("inf")
        start_distance = point_distances[0] if point_distances else float("inf")
        endpoint_distance = point_distances[-1] if point_distances else float("inf")
        exact_entry = nearest <= 1.0e-6
        within_buffer = nearest <= max(0.0, float(distance_buffer_km))
        approaching_receptor = bool(
            _math.isfinite(start_distance) and _math.isfinite(endpoint_distance) and
            endpoint_distance <= max(start_distance - 25.0, start_distance * 0.98))
        within_approach_buffer = endpoint_distance <= max(
            float(distance_buffer_km), float(approach_buffer_km))
        core_probable = bool(directionally_aligned and within_buffer)
        soft_approach = bool(directionally_aligned and approaching_receptor and
                             within_approach_buffer)
        probable = bool(core_probable or soft_approach)
        rel = bool(exact_entry or probable)
        reason = ("entered receptor region" if exact_entry else
                  f"aligned and within {float(distance_buffer_km):.0f} km" if core_probable else
                  f"aligned, approaching, and endpoint within {float(approach_buffer_km):.0f} km"
                  if soft_approach else
                  f"within {float(distance_buffer_km):.0f} km but outside direction sector"
                  if within_buffer else
                  f"aligned but endpoint remains beyond {float(approach_buffer_km):.0f} km approach tolerance"
                  if directionally_aligned else
                  "outside direction sector and distance buffer")
        st = starts.get(tid)
        per.append({"tid": tid, "start": st.strftime("%Y-%m-%d %H:%M") if st else "",
                    "traj_bearing": round(tb, 1), "cap_bearing": round(cb, 1),
                    "sector_center_deg": round(cb, 1),
                    "region_half_width_deg": round(region_half_width, 1),
                    "sector_half_width_deg": round(half_width, 1),
                    "angular_buffer_deg": round(float(angular_buffer_deg), 1),
                    "bearing_method": "circular mean of source-to-final-tail bearings",
                    "endpoint_tail_fraction": round(float(bearing_info["tail_fraction"]), 3),
                    "endpoint_points_used": int(bearing_info["n_tail_points"]),
                    "endpoint_bearing_resultant": round(
                        float(bearing_info["resultant_length"]), 3),
                    "distance_buffer_km": round(float(distance_buffer_km), 1),
                    "approach_buffer_km": round(float(approach_buffer_km), 1),
                    "nearest_receptor_km": (round(nearest, 1)
                                             if _math.isfinite(nearest) else None),
                    "endpoint_receptor_km": (round(endpoint_distance, 1)
                                              if _math.isfinite(endpoint_distance) else None),
                    "directionally_aligned": bool(directionally_aligned),
                    "within_distance_buffer": bool(within_buffer),
                    "within_approach_buffer": bool(within_approach_buffer),
                    "approaching_receptor": bool(approaching_receptor),
                    "exact_receptor_entry": bool(exact_entry),
                    "core_probable": bool(core_probable),
                    "soft_approach": bool(soft_approach),
                    "probable": bool(probable), "reason": reason,
                    "alignment": round(al, 3), "relevant": bool(rel)})
        aligns.append(al)
        if rel and st:
            rel_starts.append(st)
    timed = [(starts.get(p["tid"]), p["alignment"], p["relevant"])
             for p in per if starts.get(p["tid"])]
    sustained = _sustained_relevant_periods(timed, min_runs=3)
    n = len(per); nrel = sum(1 for p in per if p["relevant"])
    sector_info = dict(receptor_sector or {})
    if receptor_sector:
        effective_width = min(360.0, float(receptor_sector["width_deg"]) +
                              2.0 * float(angular_buffer_deg))
        sector_info.update({"angular_buffer_deg": round(float(angular_buffer_deg), 1),
                            "distance_buffer_km": round(float(distance_buffer_km), 1),
                            "approach_buffer_km": round(float(approach_buffer_km), 1),
                            "effective_width_deg": round(effective_width, 1),
                            "effective_start_deg": round(
                                (float(receptor_sector["center_deg"]) - effective_width / 2.0) % 360.0, 2),
                            "effective_end_deg": round(
                                (float(receptor_sector["center_deg"]) + effective_width / 2.0) % 360.0, 2)})
    return {"n": n, "n_relevant": nrel,
            "n_exact": sum(1 for p in per if p["exact_receptor_entry"]),
            "n_within_buffer": sum(1 for p in per if p["within_distance_buffer"]),
            "n_probable": sum(1 for p in per if p["probable"] and not p["exact_receptor_entry"]),
            "pct_relevant": round(100.0 * nrel / n, 1) if n else 0.0,
            "distance_buffer_km": round(float(distance_buffer_km), 1),
            "approach_buffer_km": round(float(approach_buffer_km), 1),
            "bearing_method": ("circular mean of bearings from the trajectory starting "
                               "point to its final 20% of points (minimum 3, maximum 12)"),
            "criterion": ("receptor-region entry OR endpoint-mean trajectory bearing inside the "
                          f"existing angular sector and either nearest pathway <= "
                          f"{float(distance_buffer_km):.0f} km, or an approaching endpoint <= "
                          f"{float(approach_buffer_km):.0f} km"),
            "threshold_deg": round(float(per[0]["sector_half_width_deg"]), 1) if per else thresh_deg,
            "sector": sector_info,
            "mean_alignment": round(sum(aligns) / len(aligns), 3) if aligns else None,
            "per": per,
            "relevant_starts": [s.strftime("%Y-%m-%d %H:%M") for s in sorted(rel_starts)],
            "highlight_min_consecutive": 3,
            "sustained_periods": [
                {"start": s.strftime("%Y-%m-%d %H:%M"),
                 "end": e.strftime("%Y-%m-%d %H:%M"), "n": count}
                for s, e, count in sustained]}


def _compress_periods(dts, gap_hours=12):
    """Kumpulkan senarai datetime jadi julat berterusan (rehat > gap_hours)."""
    import datetime as dt
    if not dts:
        return []
    dts = sorted(dts)
    out = []; s = dts[0]; p = dts[0]
    for x in dts[1:]:
        if (x - p).total_seconds() / 3600.0 > gap_hours:
            out.append((s, p)); s = x
        p = x
    out.append((s, p))
    return out


def _sustained_relevant_periods(points, min_runs=3):
    """Return relevant streaks with >= min_runs consecutive scheduled starts."""
    points = sorted((p for p in points if p[0] is not None), key=lambda p: p[0])
    if not points:
        return []
    gaps = [(b[0] - a[0]).total_seconds() / 3600.0
            for a, b in zip(points[:-1], points[1:]) if b[0] > a[0]]
    cadence = float(np.median(gaps)) if gaps else 12.0
    max_gap = max(cadence * 1.6, cadence + 1e-6)
    out = []; streak = []
    for point in points:
        when, _alignment, relevant = point
        contiguous = (not streak or
                      (when - streak[-1][0]).total_seconds() / 3600.0 <= max_gap)
        if relevant and contiguous:
            streak.append(point)
        else:
            if len(streak) >= int(min_runs):
                out.append((streak[0][0], streak[-1][0], len(streak)))
            streak = [point] if relevant else []
    if len(streak) >= int(min_runs):
        out.append((streak[0][0], streak[-1][0], len(streak)))
    return out


def plot_relevancy(per, starts, country, thresh_deg=45.0):
    """Relevancy timeline; shade only sustained runs, not isolated relevant hits."""
    half_width = (float(per[0].get("sector_half_width_deg", thresh_deg))
                  if per else float(thresh_deg))
    thr = _math.cos(_math.radians(half_width))
    pts = [(starts.get(p["tid"]), p["alignment"], p["relevant"])
           for p in per if starts.get(p["tid"])]
    pts.sort(key=lambda x: x[0])
    if not pts:
        fig, ax = plt.subplots(figsize=(11, 3)); ax.text(0.5, 0.5, "No data", ha="center")
        return _png(fig)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(12, 4.7))
    # A green upper band is earned only after three consecutive relevant runs.
    sustained = _sustained_relevant_periods(pts, min_runs=3)
    for s, e, count in sustained:
        ax.fill_between([s, e], [thr, thr], [1.05, 1.05],
                        color="#2e7d46", alpha=0.14, zorder=0,
                        label=("sustained highlight (>=3 consecutive starts)"
                               if s == sustained[0][0] else None))
    ax.axhline(thr, color="#2e7d46", ls="--", lw=1.4,
               label=f"receptor-sector edge (±{half_width:.1f}°)")
    ax.axhline(0, color="#bbb", lw=0.7)
    ax.plot(xs, ys, "-", color="#aaa", lw=0.8, zorder=1)
    relevant = [(x, y) for x, y, flag in pts if flag]
    other = [(x, y) for x, y, flag in pts if not flag]
    if other:
        ax.scatter([p[0] for p in other], [p[1] for p in other], s=35,
                   color="#b3b3b3", edgecolors="white", linewidths=0.5, zorder=3)
    if relevant:
        ax.scatter([p[0] for p in relevant], [p[1] for p in relevant], s=35,
                   color="#2e7d46", edgecolors="white", linewidths=0.5, zorder=3)
    ax.set_ylim(-1.08, 1.08)
    ax.set_ylabel("Direction alignment toward " + country + "\n(1 = receptor-sector centre)")
    ax.set_xlabel("Trajectory start time (UTC)")
    ax.set_title("Wind-transport relevancy to " + country +
                 " over time  (green band = >=3 consecutive relevant starts)")
    ax.grid(True, axis="x", alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.autofmt_xdate(rotation=30); fig.tight_layout()
    return _png(fig)


def plot_relevancy_windrose(per, country):
    """Wind rose of circular-mean source-to-final-tail transport bearings,
    dibahagi relevan vs lain, with the configured receptor sector shaded."""
    if not per:
        fig, ax = plt.subplots(figsize=(6, 6)); ax.text(0.5, 0.5, "No data", ha="center")
        return _png(fig)
    bearings = np.array([p["traj_bearing"] for p in per], float)
    relmask = np.array([bool(p["relevant"]) for p in per])
    sector_center = float(per[0].get("sector_center_deg", per[0].get("cap_bearing", 0.0)))
    sector_half = float(per[0].get("sector_half_width_deg", 45.0))
    angular_buffer = float(per[0].get("angular_buffer_deg", 0.0))
    edges = np.linspace(0, 360, 17)
    theta = np.deg2rad((edges[:-1] + edges[1:]) / 2.0)
    width = np.deg2rad(360.0 / 16) * 0.9
    hn, _ = np.histogram(bearings[~relmask] % 360.0, bins=edges)
    hr, _ = np.histogram(bearings[relmask] % 360.0, bins=edges)
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.bar(theta, hn, width=width, color="#c9c9c9", edgecolor="white",
           linewidth=0.5, label="other directions")
    ax.bar(theta, hr, width=width, bottom=hn, color="#2e7d46", edgecolor="white",
           linewidth=0.5, label="toward " + country)
    rmax = float((hn + hr).max()) if (hn + hr).size else 1.0
    rmax = max(rmax, 1.0)
    # Green angular range replaces the former single capital-bearing line.
    ax.bar(np.deg2rad(sector_center), rmax * 1.10,
           width=np.deg2rad(max(2.0 * sector_half, 0.5)), bottom=0,
           color="#62b77a", alpha=0.18, edgecolor="#2e7d46", linewidth=1.5,
           zorder=0, label=f"angular range toward {country}")
    ax.set_ylim(0, rmax * 1.15)
    ax.set_title("Overall transport wind rose — endpoint-tail mean bearing\n"
                 f"(green sector = configured {country} sector + ±{angular_buffer:.0f}° buffer)",
                 fontsize=11, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.10), fontsize=8)
    fig.tight_layout()
    return _png(fig)


def plot_relevancy_geomap(rows_by_traj, per, country, receptor_sector,
                           receptor_bbox=None, base_dir=".", location=None):
    """Map every trajectory and the buffered angular fan toward the receptor."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon as MplPolygon

    # Display thickness for the two trajectory classes. Increase/decrease these
    # values to tune the map without changing the legend or classification logic.
    relevant_line_width = 3.5
    non_relevant_line_width = 3.0

    if not rows_by_traj:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No trajectory data", ha="center", va="center")
        return _png(fig)

    rel_ids = {p["tid"] for p in per if p.get("relevant")}
    relevant_lines = []; other_lines = []; starts_xy = []; all_lon = []; all_lat = []
    for tid, seq in rows_by_traj.items():
        ordered = sorted(seq, key=lambda row: abs(float(row.get("age_h", 0.0))))
        points = [(float(row["longitude"]), float(row["latitude"]))
                  for row in ordered
                  if np.isfinite(float(row["longitude"])) and
                  np.isfinite(float(row["latitude"]))]
        if len(points) < 2:
            continue
        (relevant_lines if tid in rel_ids else other_lines).append(points)
        starts_xy.append(points[0]); all_lon.extend(p[0] for p in points)
        all_lat.extend(p[1] for p in points)

    src_lon = float(np.median([p[0] for p in starts_xy]))
    src_lat = float(np.median([p[1] for p in starts_xy]))
    centre = float(receptor_sector.get("center_deg", 0.0))
    half = float(receptor_sector.get(
        "effective_width_deg", receptor_sector.get("width_deg", 90.0))) / 2.0

    def haversine_km(lat1, lon1, lat2, lon2):
        r = 6371.0088
        p1, p2 = np.deg2rad([lat1, lat2]); dp = p2 - p1
        dl = np.deg2rad(lon2 - lon1)
        a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
        return float(2.0 * r * np.arcsin(min(1.0, np.sqrt(max(0.0, a)))))

    def destination(distance_km, bearing_deg):
        delta = float(distance_km) / 6371.0088
        phi1 = np.deg2rad(src_lat); lam1 = np.deg2rad(src_lon)
        theta = np.deg2rad(float(bearing_deg))
        phi2 = np.arcsin(np.sin(phi1) * np.cos(delta) +
                         np.cos(phi1) * np.sin(delta) * np.cos(theta))
        lam2 = lam1 + np.arctan2(np.sin(theta) * np.sin(delta) * np.cos(phi1),
                                 np.cos(delta) - np.sin(phi1) * np.sin(phi2))
        return float((np.rad2deg(lam2) + 540.0) % 360.0 - 180.0), float(np.rad2deg(phi2))

    distances = [haversine_km(src_lat, src_lon, la, lo)
                 for la, lo in zip(all_lat, all_lon)]
    if receptor_bbox:
        south, north, west, east = map(float, receptor_bbox)
        distances.extend(haversine_km(src_lat, src_lon, la, lo)
                         for la in (south, north) for lo in (west, east))
    radius_km = max(max(distances, default=0.0) * 1.03, 500.0)
    fan_arc = [destination(radius_km, centre - half + 2.0 * half * f)
               for f in np.linspace(0.0, 1.0, 121)]

    fig = plt.figure(figsize=(12.5, 8.2), dpi=125)
    ax = TH._map_axes(fig)
    try:
        TH._draw_landsea(ax, base_dir)
    except Exception:
        pass
    fan = [(src_lon, src_lat)] + fan_arc + [(src_lon, src_lat)]
    ax.add_patch(MplPolygon(fan, closed=True, facecolor="#45a965",
                            edgecolor="#278247", linewidth=1.0,
                            alpha=0.09, zorder=2))
    for bearing in (centre - half, centre + half):
        edge_lon, edge_lat = destination(radius_km, bearing)
        ax.plot([src_lon, edge_lon], [src_lat, edge_lat], "--",
                color="#278247", lw=1.1, alpha=0.7, zorder=3)
    centre_lon, centre_lat = destination(radius_km, centre)
    ax.plot([src_lon, centre_lon], [src_lat, centre_lat], "-",
            color="#278247", lw=1.0, alpha=0.45, zorder=3)
    if other_lines:
        ax.add_collection(LineCollection(other_lines, colors="#2166ac",
                          linewidths=non_relevant_line_width, alpha=0.30, zorder=4,
                          rasterized=True))
    if relevant_lines:
        ax.add_collection(LineCollection(relevant_lines, colors="#d73027",
                          linewidths=relevant_line_width, alpha=0.70, zorder=5,
                          rasterized=True))
    ax.scatter([src_lon], [src_lat], marker="*", s=125, color="#111820",
               edgecolor="white", linewidth=0.7, zorder=7)
    if receptor_bbox:
        south, north, west, east = map(float, receptor_bbox)
        # Retain the receptor region in the map extent without drawing a box.
        all_lon.extend([west, east]); all_lat.extend([south, north])
    all_lon.extend(p[0] for p in fan_arc); all_lat.extend(p[1] for p in fan_arc)
    if all_lon and all_lat:
        xpad = max((max(all_lon) - min(all_lon)) * 0.05, 0.7)
        ypad = max((max(all_lat) - min(all_lat)) * 0.05, 0.7)
        ax.set_xlim(min(all_lon) - xpad, max(all_lon) + xpad)
        ax.set_ylim(min(all_lat) - ypad, max(all_lat) + ypad)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    location = str(location or "trajectory source")
    ax.set_title(f"Trajectory relevancy from {location}", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=[
        Line2D([0], [0], color="#d73027", lw=15,
               label=f"relevant trajectory (n={len(relevant_lines)})"),
        Line2D([0], [0], color="#2166ac", lw=15,
               label=f"other trajectory (n={len(other_lines)})"),
        Patch(facecolor="#45a965", edgecolor="#278247", alpha=0.18,
              label=f"angular range toward {country}"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#111820",
               markersize=11, label="trajectory source")],
        loc="best", fontsize=8, framealpha=0.92)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return _png(fig)
