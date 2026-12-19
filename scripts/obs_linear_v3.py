"""
v3 adds SIMPLE: the mid-range window [k+, floor(1.5 n/K)), score = votes only (no spectral gate,
no distance decay), top 30, weights floored at 1e-4 (same as SIMPLE in the small-data ablation).
v2 adds RANDCAND: 190 candidates per point drawn at random from all points outside its k+ nearest
neighbours (no distance ranking at all, so candidate selection and scoring are O(n x 190)); score =
votes x spectral gate (no rank decay, since there is no rank). Run per dataset with a chosen variant list.

Observation only: LoCoN with the candidate window [k+, floor(1.5 n/K))
(ORIG, n^2/K candidate pairs) versus a fixed window [k+, 200) (LINEAR, 190 candidates per point).
Everything else is the ORIG generator: votes (KMeans, diagonal GMM, Ward, NJW) x spectral gate x
distance decay, top 30, weights floored at 1e-4, operator M(lam) = L+ + lam (I + D-^-1/2 A- D-^-1/2),
lam* = clip(gap/2, 0.04, 0.10) and lam = 0.1.
Large-n differences from the small-n code, the same for both windows: Ward uses the kNN graph as
connectivity (full Ward needs n^2 memory); data are the PCA-50 arrays of the anchor experiment.
Both windows use exact brute-force distances, so their distance pass is the same n^2 work; what the fixed
window removes is the sort and the scoring over n^2/K candidates.
"""
import importlib.util
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("lv", os.path.join(os.path.dirname(os.path.abspath(__file__)), "locon_validate.py"))
lv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lv)
KP, KN, ETA = lv.KP, lv.KN, lv.ETA
CAP = 200


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2


def knn_graph(X, B=512):
    from sklearn.metrics import pairwise_distances
    n = len(X)
    knn = np.empty((n, KP), np.int32)
    for a in range(0, n, B):
        b = min(n, a + B)
        D = pairwise_distances(X[a:b], X)
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        p = np.argpartition(D, KP, axis=1)[:, :KP]
        o = np.argsort(np.take_along_axis(D, p, 1), axis=1, kind="stable")
        knn[a:b] = np.take_along_axis(p, o, 1)
    return knn


def views(X, knn, z, K, seed):
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.mixture import GaussianMixture
    n = len(X)
    Ap = lv.sym(np.repeat(np.arange(n), KP), knn.ravel(), np.ones(n * KP), n)
    t = time.time()
    ward = AgglomerativeClustering(n_clusters=K, linkage="ward", connectivity=Ap).fit_predict(X)
    t_ward = time.time() - t
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(X)
    gm = GaussianMixture(n_components=K, covariance_type="diag", random_state=seed).fit_predict(X)
    return (km, gm, ward, z), t_ward


def locon_graph(X, vs, nj, K, hi, votes_only=False):
    """ORIG scoring on the window [KP, hi), candidates from exact distances, rows in chunks."""
    from sklearn.metrics import pairwise_distances
    n = len(X)
    L = hi - KP
    dec = 1 - 0.25 * np.arange(L) / max(1, L - 1)
    U0 = nj["U0"]
    B = max(16, min(int(2e7 // max(1, L * max(K, 1))), int(2e7 // n)))
    rr, cc, ww = [], [], []
    t_dist = 0.0
    for a in range(0, n, B):
        b = min(n, a + B)
        t = time.time()
        D = pairwise_distances(X[a:b], X)
        t_dist += time.time() - t
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        p = np.argpartition(D, hi, axis=1)[:, :hi]
        o = np.argsort(np.take_along_axis(D, p, 1), axis=1, kind="stable")
        C = np.take_along_axis(p, o, 1)[:, KP:hi]
        rows = np.arange(a, b)
        V = np.zeros(C.shape, float)
        for v in vs:
            V += (v[C] != v[rows, None])
        if votes_only:
            sc = V / 4.0
        else:
            sc = (V / 4.0) * np.clip(0.5 * (1 + np.einsum("bk,blk->bl", U0[rows], U0[C])), 0.1, 1.0) * dec
        top = np.argsort(-sc, axis=1, kind="stable")[:, :KN]
        rr.append(np.repeat(rows, KN))
        cc.append(np.take_along_axis(C, top, 1).ravel())
        ww.append(np.maximum(np.take_along_axis(sc, top, 1), 1e-4).ravel())
    # bytes of the per-chunk candidate work arrays (C int64, V, score, gate float64, einsum B x L x K)
    chunk_mb = B * L * (8 * 4 + 8 * K) / 1024 ** 2 + B * n * 8 / 1024 ** 2
    return np.concatenate(rr), np.concatenate(cc), np.concatenate(ww), t_dist, chunk_mb, B


def locon_graph_randcand(vs, nj, K, knn, seed, L=CAP - KP, B=4096):
    n = len(knn)
    U0 = nj["U0"]
    rng = np.random.RandomState(seed * 7919 + 1)
    rr, cc, ww = [], [], []
    for a in range(0, n, B):
        b = min(n, a + B)
        rows = np.arange(a, b)
        C = rng.randint(0, n, size=(b - a, L))
        while True:
            s = np.sort(C, axis=1)
            bad = ((s[:, 1:] == s[:, :-1]).any(axis=1) | (C == rows[:, None]).any(axis=1)
                   | (C[:, :, None] == knn[rows][:, None, :]).any(axis=(1, 2)))
            if not bad.any():
                break
            C[bad] = rng.randint(0, n, size=(int(bad.sum()), L))
        V = np.zeros(C.shape, float)
        for v in vs:
            V += (v[C] != v[rows, None])
        sc = (V / 4.0) * np.clip(0.5 * (1 + np.einsum("bk,blk->bl", U0[rows], U0[C])), 0.1, 1.0)
        top = np.argsort(-sc, axis=1, kind="stable")[:, :KN]
        rr.append(np.repeat(rows, KN))
        cc.append(np.take_along_axis(C, top, 1).ravel())
        ww.append(np.maximum(np.take_along_axis(sc, top, 1), 1e-4).ravel())
    chunk_mb = B * L * (8 * 4 + 8 * K) / 1024 ** 2
    return np.concatenate(rr), np.concatenate(cc), np.concatenate(ww), 0.0, chunk_mb, B


def run_one(name, X, y, K, seed, out_csv, variants=("ORIG", "LINEAR", "RANDCAND")):
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score as ARI
    from sklearn.metrics import normalized_mutual_info_score as NMI
    n = len(y)
    rec = dict(dataset=name, n=n, K=K, seed=seed)
    t = time.time(); knn = knn_graph(X); rec["t_knn_s"] = time.time() - t
    t = time.time(); nj = lv.njw(knn, n, K, seed); rec["t_njw_s"] = time.time() - t
    a0, m0 = ARI(y, nj["z"]), NMI(y, nj["z"])
    t = time.time(); vs, t_ward = views(X, knn, nj["z"], K, seed); rec["t_votes_s"] = time.time() - t
    rec["t_ward_s"] = t_ward
    lam_star = float(np.clip(nj["gap"] / 2.0, 0.04, 0.10))
    hi_orig = min(n - 1, max(KP + 1 + KN, int(np.floor(ETA * n / K))))
    rows = []
    graphs = {}
    plan = {"ORIG": hi_orig, "LINEAR": min(hi_orig, CAP), "RANDCAND": CAP, "SIMPLE": hi_orig}
    for var in variants:
        hi = plan[var]
        t = time.time()
        if var == "RANDCAND":
            r, c, w, t_dist, chunk_mb, B = locon_graph_randcand(vs, nj, K, knn, seed)
        else:
            r, c, w, t_dist, chunk_mb, B = locon_graph(X, vs, nj, K, hi, votes_only=(var == "SIMPLE"))
        graphs[var] = (r, c, w)
        rows.append(dict(rec, variant=var, hi=hi, candidates_per_point=hi - KP, t_cand_total_s=time.time() - t,
                         t_cand_dist_s=t_dist, chunk_rows=B, chunk_work_mb=chunk_mb))
    jac = np.nan
    out = []
    for row in rows:
        r, c, w = graphs[row["variant"]]
        st = lv.graph_stats(r, c, w, y, nj["z"], n)
        N = lv.norm_own(lv.sym(r, c, w, n))
        for lam, kind in ((lam_star, "star"), (0.1, "fixed")):
            t = time.time()
            M = lv.operator(nj["Lp"], N, lam, n)
            ev, V = lv.eig_std(M, K + 1, seed, n)
            z = lv.kmeans(V[:, :K], K, seed)
            res = float(np.max(np.linalg.norm(M @ V - V * ev, axis=0)))
            a, m = ARI(y, z), NMI(y, z)
            out.append(dict(row, lam=lam, lam_kind=kind, ari_njw=a0, nmi_njw=m0, ari=a, nmi=m, dARI_vs_njw=a - a0,
                            jaccard_orig_linear=jac, eig_resid_max=res, t_solve_s=time.time() - t,
                            peak_rss_gb=rss_gb(), **{f"g_{k}": v for k, v in st.items()}))
    df = pd.DataFrame(out)
    df.to_csv(out_csv + ".tmp", index=False)
    os.replace(out_csv + ".tmp", out_csv)
    return df


def main(jobs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    for i, (name, path, K, n_sub, seed, variants) in enumerate(jobs, 1):
        f = os.path.join(out_dir, f"{name}__n{n_sub}__s{seed}.csv")
        if os.path.exists(f):
            print(f"[{i}/{len(jobs)}] {name} n={n_sub} s{seed} done", flush=True)
            continue
        if path not in data:
            d = np.load(path)
            data[path] = (d["X"], d["y"])
        X, y = data[path]
        if n_sub < len(y):
            idx = np.sort(np.random.RandomState(0).choice(len(y), n_sub, replace=False))
            X, y = X[idx], y[idx]
        t = time.time()
        df = run_one(name, np.ascontiguousarray(X), y, K, seed, f, variants)
        g = df[df.lam_kind == "star"].set_index("variant")
        msg = "  ".join(f"{v}={g.loc[v, 'ari']:.4f} ({g.loc[v, 't_cand_total_s']:.0f}s)" for v in variants)
        print(f"[{i}/{len(jobs)}] {name} n={n_sub} s{seed} {time.time() - t:.0f}s  NJW={g.ari_njw.iloc[0]:.4f}  {msg}  "
              f"RSS {g.peak_rss_gb.max():.2f}GB", flush=True)


if __name__ == "__main__":
    main(eval(sys.argv[1]), sys.argv[2])
