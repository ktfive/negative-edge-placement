#!/usr/bin/env python3
# certificate_rates.py -- Proposition 1 certificate statistics on the original factorial constraint sets (same seeds): h_{K+1} < mu_{N+1}, validity of the computable separation, bound values, and exact-subspace verification for n <= 1,500
# Usage:
#   python scripts/certificate_rates.py --smoke    # Seeds + Sonar, 2 seeds (about a minute)
#   python scripts/certificate_rates.py            # full run (3,960 settings x 2 bands)
# Output: ./results_cert_rate_v1.jsonl (appended incrementally; re-running the same command resumes).
# Requirements: numpy, scipy, scikit-learn. CPU only. Datasets are fetched from OpenML on first use
# and cached under ./data_cache/.

VERSION = "certificate_rates 2026-12-19"
import argparse, json, os, time
import numpy as np
_me = os.path.abspath(__file__)
print(f"[version] {VERSION}  file {_me}  mtime {time.ctime(os.path.getmtime(_me))}", flush=True)

import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()

HOME_OUT = "."
OUT = args.out or os.path.join(HOME_OUT, "results_cert_rate_v1.jsonl")
DATA = os.path.join(HOME_OUT, "data_cache")
os.makedirs(DATA, exist_ok=True)

KP, K_NEG = 10, 20
LAMS = list(np.round(np.geomspace(0.005, 0.5, 12), 5))
PIS = (0.7, 0.9)
GEOMS = ("near_a", "near_b", "rand")
N_EXTRA = (30, 100)
SEEDS = range(2) if (args.smoke or args.selftest) else range(5)
EXACT_MAX_N = 1500

SPECS = [
    ("Seeds", dict(name="seeds", version=1), None), ("Glass", dict(data_id=41), None),
    ("Ionosphere", dict(data_id=59), None), ("Vehicle", dict(data_id=54), None),
    ("Segmentation", dict(data_id=36), None), ("Yeast", dict(data_id=181), None),
    ("Sonar", dict(data_id=40), None), ("Ecoli", dict(data_id=39), None),
    ("Optdigits", dict(data_id=28), None), ("Pendigits", dict(data_id=32), None),
    ("Letter-5k", dict(data_id=6), 5000),
]
if args.smoke:
    SPECS = [s for s in SPECS if s[0] in ("Seeds", "Sonar")]

def load_openml(name, kw, sub):
    cache = os.path.join(DATA, f"{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache); return z["X"], z["y"]
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import LabelEncoder
    print(f"[download] {name} ...", flush=True)
    ds = fetch_openml(**kw, as_frame=True, parser="auto", data_home=os.path.join(DATA, "openml"))
    X = ds.data.select_dtypes(include=[np.number]).dropna(axis=1).to_numpy(dtype=float)
    y = LabelEncoder().fit_transform(ds.target.astype(str))
    if sub:
        from sklearn.model_selection import StratifiedShuffleSplit
        idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=sub, random_state=0).split(X, y))
        X, y = X[idx], y[idx]
    np.savez(cache, X=X, y=y); return X, np.asarray(y)

def prepare(name, X, y):
    cache = os.path.join(DATA, f"prep_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache); return z["Xv"], z["y"], z["order"]
    from sklearn.decomposition import PCA
    from sklearn.metrics import pairwise_distances
    Xs = StandardScaler().fit_transform(X); n, dim = Xs.shape
    Xv = PCA(n_components=64, random_state=0).fit_transform(Xs) if dim > 128 else Xs
    order = np.empty((n, n - 1), dtype=np.int32); B = 512
    for a in range(0, n, B):
        b = min(n, a + B); D = pairwise_distances(Xs[a:b], Xs)
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        order[a:b] = np.argsort(D, axis=1, kind="stable")[:, : n - 1].astype(np.int32)
    np.savez(cache, Xv=Xv, y=np.asarray(y), order=order); return Xv, np.asarray(y), order

def sym_ones(r, c, n):
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); return 0.5 * (A + A.T)
def norm_own(A):
    d = np.asarray(A.sum(1)).ravel(); inv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
    return (sp.diags(inv) @ A @ sp.diags(inv)).tocsr()
def rownorm(U): return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

def lowest(M, k, n):
    if n <= 3000:
        ev, V = eigh(M.toarray(), subset_by_index=[0, k - 1]); return ev, V
    v0 = np.random.RandomState(0).normal(size=n)
    ev, V = eigsh(M.tocsc(), k=k, sigma=-1e-3, which="LM", v0=v0)
    o = np.argsort(ev); return ev[o], V[:, o]

def precompute_near(Xf, y, max_err, batch=1024):
    n = len(y); out = np.empty((n, max_err), dtype=np.int64)
    X64 = np.ascontiguousarray(Xf, dtype=np.float64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c); Xc = X64[ic]; nc = len(ic); k = min(max_err, nc - 1)
        sq = np.einsum("ij,ij->i", Xc, Xc); oc = np.empty((nc, max_err), dtype=np.int64)
        for s in range(0, nc, batch):
            e = min(s + batch, nc)
            D = sq[s:e, None] + sq[None, :] - 2.0 * (Xc[s:e] @ Xc.T)
            D[np.arange(e - s), np.arange(s, e)] = np.inf
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
            o = np.argsort(np.take_along_axis(D, part, axis=1), axis=1, kind="stable")
            ch = np.take_along_axis(part, o, axis=1)
            if k < max_err: ch = np.hstack([ch, np.repeat(ch[:, -1:], max_err - k, axis=1)])
            oc[s:e] = ch
        out[ic] = ic[oc]
    return out

def draw_distinct(rng, high, nrow, k):
    out = rng.randint(0, high, size=(nrow, k))
    if k <= 1: return out
    while True:
        s = np.sort(out, axis=1); bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
        if bad.size == 0: return out
        out[bad] = rng.randint(0, high, size=(bad.size, k))

def build_constraints(y, pi, geom, near_idx, seed):
    """Same as anchor_graph_experiments.build_constraints."""
    n = len(y); rng = np.random.RandomState(seed)
    n_corr = int(round(K_NEG * pi)); n_err = K_NEG - n_corr
    cols = np.empty((n, K_NEG), dtype=np.int64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c); pool = np.flatnonzero(y != c); nc = len(ic)
        pos = draw_distinct(rng, len(pool), nc, n_corr) if len(pool) >= n_corr else rng.randint(0, len(pool), size=(nc, n_corr))
        cd = pool[pos]
        if n_err > 0:
            if geom in ("near_a", "near_b"):
                ed = near_idx[ic, :n_err]
            else:
                p = draw_distinct(rng, nc - 1, nc, n_err) if nc - 1 >= n_err else rng.randint(0, nc - 1, size=(nc, n_err))
                p = p + (p >= np.arange(nc)[:, None]); ed = ic[p]
            cols[ic] = np.hstack([cd, ed])
        else:
            cols[ic] = cd
    rows = np.repeat(np.arange(n), K_NEG); cc = cols.ravel()
    assert not np.any(rows == cc)
    S_dir = sp.csr_matrix((np.ones(n * K_NEG), (rows, cc)), shape=(n, n))
    return (0.5 * (S_dir + S_dir.T)).tocsr()

def sin_theta_max(U1, U2):
    Q1 = np.linalg.qr(U1)[0]; Q2 = np.linalg.qr(U2)[0]
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False).min(); return float(np.sqrt(max(0.0, 1 - s * s)))

def selftest_data():
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=[150, 150, 60, 30, 5, 2, 2], n_features=8, centers=None, cluster_std=2.0, random_state=0)
    return [("Blobs-selftest", X, y)]

def main():
    done_ds = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
                if r.get("type") == "done": done_ds.add(r["dataset"])
            except Exception: pass
    datasets = selftest_data() if args.selftest else [(nm, *load_openml(nm, kw, sub)) for nm, kw, sub in SPECS]
    fout = open(OUT, "a"); t0 = time.time()
    for di, (name, X, y) in enumerate(datasets):
        if name in done_ds:
            print(f"[{name}] already done, skipping", flush=True); continue
        Xv, y, order = prepare(name, X, y); n, K = len(y), len(np.unique(y))
        r = np.repeat(np.arange(n), KP)
        Ap = sym_ones(r, np.asarray(order[:, :KP]).ravel(), n)
        Lp = (sp.eye(n, format="csr") - norm_own(Ap)).tocsr()
        Nall = min(n - 1, K + max(N_EXTRA) + 1)          # mu_{N+1} is needed: compute one extra
        mu, V = lowest(Lp, Nall, n)
        VK = V[:, :K]; U0 = rownorm(VK)
        near = {"near_a": precompute_near(np.asarray(Xv, float), y, 6), "near_b": precompute_near(U0, y, 6), "rand": None}
        exact = n <= EXACT_MAX_N
        print(f"[{name}] n={n} K={K} baseline: {Nall} eigenpairs computed; exact check={'yes' if exact else 'no'}", flush=True)
        cnt = 0
        for seed in SEEDS:
            for pi in PIS:
                for gi, g in enumerate(GEOMS):
                    S = build_constraints(y, pi, g, near[g], seed * 10 + gi + 1)
                    Nn = norm_own(S)
                    Bm = V.T @ (Nn @ V)
                    for lam in LAMS:
                        M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                        UK_true = None
                        if exact:
                            _, UK_true = lowest(M, K, n)
                        for ex in N_EXTRA:
                            Nb = min(Nall - 1, K + ex)
                            H = np.diag(mu[:Nb]) + lam * (np.eye(Nb) + Bm[:Nb, :Nb])
                            h, W = eigh(H)
                            muN1 = float(mu[Nb])                    # μ_{N+1}
                            hK, hK1 = float(h[K - 1]), float(h[K])
                            cond_hK, cond_hK1 = hK < muN1, hK1 < muN1
                            e = lam; eta = muN1 - hK1
                            lb = hK1 - 2 * e * e / (eta + np.sqrt(eta * eta + 4 * e * e)) if eta > 0 else -np.inf
                            a = max(lb, float(mu[K]))                # another lower bound: lambda_{K+1}(M) >= mu_{K+1}(L+)
                            delta_hat = a - hK
                            Uh = V[:, :Nb] @ W[:, :K]
                            R = M @ Uh - Uh * h[:K]
                            rho = float(np.linalg.svd(R, compute_uv=False).max())
                            rec = dict(type="cert", version=VERSION, dataset=name, n=n, K=K, seed=seed, pi=pi, geom=g,
                                       lam=lam, band=ex, mu_N1=muN1, h_K=hK, h_K1=hK1, cond_hK=bool(cond_hK),
                                       cond_hK1=bool(cond_hK1), delta_hat=float(delta_hat), valid=bool(delta_hat > 0),
                                       rho=rho, bound=float(rho / delta_hat) if delta_hat > 0 else None)
                            if UK_true is not None:
                                st = sin_theta_max(Uh, UK_true); rec["sin_true"] = st
                                rec["bound_holds"] = (rec["bound"] is None) or (rec["bound"] + 1e-9 >= st)
                            fout.write(json.dumps(rec) + "\n")
                        cnt += 1
                    fout.flush()
            el = time.time() - t0
            print(f"  [{name}] seed {seed} done  dataset {di+1}/{len(datasets)}  elapsed {el/60:.1f} min", flush=True)
        fout.write(json.dumps(dict(type="done", dataset=name, settings=cnt)) + "\n"); fout.flush()
    fout.close()
    # summary
    rows = [json.loads(l) for l in open(OUT)]; rows = [r for r in rows if r["type"] == "cert"]
    print("\n==== certificate statistics (all settings) ====")
    for ex in N_EXTRA:
        rr = [r for r in rows if r["band"] == ex]; m = len(rr)
        if not m: continue
        print(f"K+{ex}: settings {m}  h_K<mu_N+1: {100*np.mean([r['cond_hK'] for r in rr]):.1f}%  "
              f"h_K+1<mu_N+1: {100*np.mean([r['cond_hK1'] for r in rr]):.1f}%  valid bound (delta_hat>0): {100*np.mean([r['valid'] for r in rr]):.1f}%")
        v = [r for r in rr if r["valid"]]
        if v:
            b = np.array([r["bound"] for r in v]); print(f"       median bound of valid cases {np.median(b):.3g}  90th percentile {np.percentile(b,90):.3g}  share <= 0.1 {100*np.mean(b<=0.1):.1f}%")
        ch = [r for r in rr if "bound_holds" in r and r["bound"] is not None]
        if ch: print(f"       exact check on {len(ch)} valid bounds: bound holds {100*np.mean([r['bound_holds'] for r in ch]):.1f}%  median true sin(Theta) {np.median([r['sin_true'] for r in ch]):.2g}")
    print(f"\n[done] results in {OUT}.", flush=True)

main()
