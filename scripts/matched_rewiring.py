#!/usr/bin/env python3
# matched_rewiring.py -- matched rewiring control: Near-b vs. Rand-DP with shared correct edges and identical per-node negative degrees (asserted), 11 datasets x 5 seeds x 2 precisions x 12 couplings
# Usage:
#   python scripts/matched_rewiring.py --smoke     # Seeds + Sonar, 2 seeds (a few minutes)
#   python scripts/matched_rewiring.py             # full run (2,640 eigensolves)
# Output: ./results_dp_strict_v1.jsonl (appended incrementally; re-running the same command resumes).
# Requirements: numpy, scipy, scikit-learn. CPU only. Datasets are fetched from OpenML on first use
# and cached under ./data_cache/.

VERSION = "matched_rewiring 2026-12-19"
import argparse, json, os, sys, time
import numpy as np

_me = os.path.abspath(__file__)
print(f"[version] {VERSION}  file {_me}  mtime {time.ctime(os.path.getmtime(_me))}", flush=True)

import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, lobpcg
import warnings
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="run Seeds and Sonar only, 2 seeds")
ap.add_argument("--selftest", action="store_true", help="offline self-test on synthetic data")
ap.add_argument("--out", default=None)
ap.add_argument("--iter_min_n", type=int, default=3000, help="for n above this value use warm-started LOBPCG (falls back to the exact solve if the residual is too large)")
args = ap.parse_args()

HOME_OUT = "."
OUT = args.out or os.path.join(HOME_OUT, "results_dp_strict_v1.jsonl")
DATA = os.path.join(HOME_OUT, "data_cache")
os.makedirs(DATA, exist_ok=True)

KP, K_NEG = 10, 20
LAMS = list(np.round(np.geomspace(0.005, 0.5, 12), 5))
PIS = (0.7, 0.9)
SEEDS = range(2) if (args.smoke or args.selftest) else range(5)

# ---------------- data ----------------
SPECS = [  # (name, fetch_openml arguments, subsample size after download)
    ("Seeds", dict(name="seeds", version=1), None),
    ("Glass", dict(data_id=41), None),
    ("Ionosphere", dict(data_id=59), None),
    ("Vehicle", dict(data_id=54), None),
    ("Segmentation", dict(data_id=36), None),
    ("Yeast", dict(data_id=181), None),
    ("Sonar", dict(data_id=40), None),
    ("Ecoli", dict(data_id=39), None),
    ("Optdigits", dict(data_id=28), None),
    ("Pendigits", dict(data_id=32), None),
    ("Letter-5k", dict(data_id=6), 5000),
]
if args.smoke:
    SPECS = [s for s in SPECS if s[0] in ("Seeds", "Sonar")]

def load_openml(name, kw, sub):
    cache = os.path.join(DATA, f"{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], z["y"]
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
    np.savez(cache, X=X, y=y)
    return X, np.asarray(y)

def selftest_data():
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=[150, 150, 60, 30, 5, 2, 2], n_features=8, centers=None, cluster_std=2.0, random_state=0)  # includes classes with 2 and 5 points, as in Ecoli
    return [("Blobs-selftest", X, y)]

# ---------------- preprocessing (same as locon_validate.prepare) ----------------
def prepare(name, X, y):
    cache = os.path.join(DATA, f"prep_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Xv"], z["y"], z["order"]
    from sklearn.decomposition import PCA
    from sklearn.metrics import pairwise_distances
    Xs = StandardScaler().fit_transform(X)
    n, dim = Xs.shape
    Xv = PCA(n_components=64, random_state=0).fit_transform(Xs) if dim > 128 else Xs
    order = np.empty((n, n - 1), dtype=np.int32)
    B = 512
    for a in range(0, n, B):
        b = min(n, a + B)
        D = pairwise_distances(Xs[a:b], Xs)
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        order[a:b] = np.argsort(D, axis=1, kind="stable")[:, : n - 1].astype(np.int32)
    np.savez(cache, Xv=Xv, y=np.asarray(y), order=order)
    return Xv, np.asarray(y), order

def sym_ones(r, c, n):
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return 0.5 * (A + A.T)

def norm_own(A):
    d = np.asarray(A.sum(1)).ravel()
    inv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
    return (sp.diags(inv) @ A @ sp.diags(inv)).tocsr()

def rownorm(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)

def lowest(M, k, n, Vinit=None, rng=None):
    """Smallest k eigenpairs; returns (evals, evecs, resid, method).
    Small n: dense exact solve. Large n: if Vinit is given, warm-started LOBPCG (initialised from the previous
    lambda, plus 8 random columns, Jacobi preconditioner, tol 1e-7); if the residual exceeds 1e-5, falls back to
    the exact shift-invert solve. Validated against exact solves: subspace difference <= 1.4e-7."""
    if n <= 3000 and n <= args.iter_min_n:
        Md = M.toarray()
        ev, V = eigh(Md, subset_by_index=[0, k - 1])
        return ev, V, float(np.linalg.norm(M @ V - V * ev, axis=0).max()), "dense"
    if Vinit is not None and n > args.iter_min_n:
        X0 = np.hstack([Vinit, rng.randn(n, 8)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ev, V = lobpcg(M, X0, M=sp.diags(1.0 / M.diagonal()), largest=False, tol=1e-7, maxiter=500)
        o = np.argsort(ev)[:k]; ev, V = ev[o], V[:, o]
        resid = float(np.linalg.norm(M @ V - V * ev, axis=0).max())
        if resid <= 1e-5:
            return ev, V, resid, "lobpcg"
    try:
        ev, V = eigsh(M, k=k, sigma=-0.01, which="LM", mode="normal")
    except Exception:
        ev, V = eigsh(M, k=k, which="SA", tol=1e-7)
    o = np.argsort(ev); ev, V = ev[o], V[:, o]
    return ev, V, float(np.linalg.norm(M @ V - V * ev, axis=0).max()), "shift-invert"

def precompute_near(Xf, y, max_err, batch=1024):
    n = len(y)
    out = np.empty((n, max_err), dtype=np.int64)
    X64 = np.ascontiguousarray(Xf, dtype=np.float64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        Xc = X64[ic]; nc = len(ic); k = min(max_err, nc - 1)
        sq = np.einsum("ij,ij->i", Xc, Xc)
        oc = np.empty((nc, max_err), dtype=np.int64)
        for s in range(0, nc, batch):
            e = min(s + batch, nc)
            D = sq[s:e, None] + sq[None, :] - 2.0 * (Xc[s:e] @ Xc.T)
            D[np.arange(e - s), np.arange(s, e)] = np.inf
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
            o = np.argsort(np.take_along_axis(D, part, axis=1), axis=1, kind="stable")
            ch = np.take_along_axis(part, o, axis=1)
            if k < max_err:
                ch = np.hstack([ch, np.repeat(ch[:, -1:], max_err - k, axis=1)])
            oc[s:e] = ch
        out[ic] = ic[oc]
    return out

def draw_distinct(rng, high, nrow, k):
    out = rng.randint(0, high, size=(nrow, k))
    if k <= 1:
        return out
    while True:
        s = np.sort(out, axis=1)
        bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
        if bad.size == 0:
            return out
        out[bad] = rng.randint(0, high, size=(bad.size, k))

# ---------------- strictly matched graph construction ----------------
def build_correct(y, n_corr, rng):
    """Shared correct-edge targets (cross-class), n_corr per vertex."""
    n = len(y)
    cd = np.empty((n, n_corr), dtype=np.int64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        pool = np.flatnonzero(y != c)
        if len(pool) >= n_corr:
            pos = draw_distinct(rng, len(pool), len(ic), n_corr)
        else:
            pos = rng.randint(0, len(pool), size=(len(ic), n_corr))
        cd[ic] = pool[pos]
    return cd

def rewire_exact(y, E1, rng, max_try=500):
    """Within-class rewiring E1 -> E2: shuffle the target multiset class by class, keeping the number of entries per row
    and the multiset of each column (in-degree), with no self-loops. If a class has no valid rewiring different from
    the original arrangement under the no-self-loop rule (e.g. a class with only 2 points), that class keeps its
    original arrangement (still a valid degree-preserving arrangement) and is counted. Returns (E2, number of classes
    kept, number of classes actually changed)."""
    n, n_err = E1.shape
    E2 = E1.copy()
    n_forced = 0; n_moved = 0
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        flat0 = E1[ic].ravel().copy()
        rows = np.repeat(ic, n_err)
        flat = flat0.copy()
        ok = False
        for _ in range(max_try):
            rng.shuffle(flat)
            bad = np.flatnonzero(flat == rows)
            good = np.flatnonzero(flat != rows)
            if bad.size and good.size:
                for b in bad:
                    g = good[rng.randint(len(good))]
                    if flat[g] != rows[b] and flat[b] != rows[g]:
                        flat[b], flat[g] = flat[g], flat[b]
            if not np.any(flat == rows):
                ok = True
                break
        if (not ok) or np.array_equal(flat, flat0):
            E2[ic] = flat0.reshape(len(ic), n_err)
            n_forced += 1
        else:
            E2[ic] = flat.reshape(len(ic), n_err)
            n_moved += 1
    return E2, n_forced, n_moved

def assert_matched(y, E1, E2, n):
    assert E1.shape == E2.shape
    assert not np.any(E2 == np.arange(n)[:, None]), "E2 has self-loops"
    assert np.all(y[E2.ravel()] == np.repeat(y, E2.shape[1])), "E2 has cross-class error edges"
    b1 = np.bincount(E1.ravel(), minlength=n); b2 = np.bincount(E2.ravel(), minlength=n)
    assert np.array_equal(b1, b2), "error in-degrees differ"
    return int(np.abs(b1 - b2).max())

def directed_to_S(cd, ed, n):
    cols = np.hstack([cd, ed]) if ed is not None else cd
    rows = np.repeat(np.arange(n), cols.shape[1])
    S = sp.csr_matrix((np.ones(rows.size), (rows, cols.ravel())), shape=(n, n))
    return (0.5 * (S + S.T)).tocsr()

# ---------------- main ----------------
def main():
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
                if r.get("type") == "run":
                    done.add((r["dataset"], r["seed"], r["pi"], r["geom"], r["lam"]))
            except Exception:
                pass
    if done:
        print(f"[resume] {len(done)} records found; skipping finished solves", flush=True)

    datasets = selftest_data() if args.selftest else [(nm, *load_openml(nm, kw, sub)) for nm, kw, sub in SPECS]
    total = len(datasets) * len(SEEDS) * len(PIS) * 2 * len(LAMS)
    k = 0; t0 = time.time()
    fout = open(OUT, "a")

    per_ds = len(SEEDS) * len(PIS) * 2 * len(LAMS)
    for name, X, y in datasets:
        if sum(1 for kk in done if kk[0] == name) >= per_ds:
            k += per_ds
            print(f"[{name}] already done, skipping", flush=True)
            continue
        Xv, y, order = prepare(name, X, y)
        n, K = len(y), len(np.unique(y))
        r = np.repeat(np.arange(n), KP)
        Ap = sym_ones(r, np.asarray(order[:, :KP]).ravel(), n)
        Lp = (sp.eye(n, format="csr") - norm_own(Ap)).tocsr()
        mu, V, res0, _ = lowest(Lp, K + 1, n)
        rngL = np.random.RandomState(31)
        VK = V[:, :K]
        U0 = rownorm(VK)
        near_b = precompute_near(U0, y, 6)
        print(f"[{name}] n={n} K={K} gap+={mu[K]-mu[K-1]:.2e} baseline residual {res0:.1e}", flush=True)
        for seed in SEEDS:
            ari0 = ARI(y, KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(U0))
            for pi in PIS:
                n_corr = int(round(K_NEG * pi)); n_err = K_NEG - n_corr
                rngR = np.random.RandomState(7000 + seed * 10 + int(pi * 10))
                rngW = np.random.RandomState(9000 + seed * 10 + int(pi * 10))
                cd = build_correct(y, n_corr, rngR)          # shared by both arms
                E1 = near_b[:, :n_err].copy()
                E2, n_forced, n_moved = rewire_exact(y, E1, rngW)
                maxdiff = assert_matched(y, E1, E2, n)
                S1 = directed_to_S(cd, E1, n); S2 = directed_to_S(cd, E2, n)
                d1 = np.asarray(S1.sum(1)).ravel(); d2 = np.asarray(S2.sum(1)).ravel()
                deg_max = float(np.abs(d1 - d2).max())
                assert deg_max == 0.0, f"symmetrized negative degrees differ, max={deg_max}"
                fout.write(json.dumps(dict(type="degcheck", version=VERSION, dataset=name, seed=seed,
                    pi=pi, err_indeg_maxdiff=maxdiff, sym_deg_maxdiff=deg_max,
                    e_changed=float((E1 != E2).mean()), classes_forced_identity=int(n_forced), classes_rewired=int(n_moved))) + "\n"); fout.flush()
                for geom, S in (("near_b_strict", S1), ("rand_dp_strict", S2)):
                    Nn = norm_own(S)
                    Vprev = V  # each lambda sweep starts from the baseline K+1 eigenvectors
                    for lam in LAMS:
                        key = (name, seed, pi, geom, lam)
                        k += 1
                        if key in done:
                            continue
                        M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                        ev, U, resid, solver = lowest(M, K + 1, n, Vinit=Vprev, rng=rngL)
                        Vprev = U
                        z = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(rownorm(U[:, :K]))
                        a = ARI(y, z)
                        fout.write(json.dumps(dict(type="run", version=VERSION, dataset=name, n=n, K=K,
                            seed=seed, pi=pi, geom=geom, lam=lam, ari_njw=float(ari0), ari=float(a),
                            U=float(a - ari0), lost_true=float(K - np.sum((VK.T @ U[:, :K]) ** 2)),
                            eig_resid=resid, solver=solver)) + "\n"); fout.flush()
                        el = time.time() - t0
                        print(f"[{k}/{total}] {name} seed {seed} π={pi} {geom} λ={lam}  "
                              f"elapsed {el/60:.1f} min  ETA {el/max(k-len(done),1)*(total-k)/60:.0f} min", flush=True)
    fout.close()
    # summary
    import collections
    agg = collections.defaultdict(list)
    for line in open(OUT):
        r = json.loads(line)
        if r.get("type") == "run" and r["lam"] == 0.5:
            agg[(r["pi"], r["geom"])].append(r["U"])
    print("\n==== lambda=0.5 summary (mean U per dataset x seed) ====")
    for kk in sorted(agg):
        print(f"  π={kk[0]} {kk[1]}: mean U = {np.mean(agg[kk]):+.4f}  (n={len(agg[kk])})")
    print(f"\n[done] results in {OUT}.", flush=True)

main()
