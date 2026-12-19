"""
conc_exp_v1 -- does CONCENTRATION of erroneous edges matter at a fixed error count?

Motivated by the real-constraint finding (every erroneous edge touches a mislabeled node): compare, at the
same expected error count and the same k_neg = 20, errors whose same-class partners are drawn uniformly
(RAND, as in flip_pred_v1) against errors whose partners are drawn only from a 'hot pool' P of 5% of the
nodes (CONC) -- so error edges concentrate on few nodes, as under real annotation noise.
Pre-specified expectation (Corollary 1): at equal count, concentrated errors supply localized competitor
load and should harm at least as much as spread errors. Reported either way.
Same operator, datasets, lambdas and seeds as flip_pred_v1; full solves with recorded residuals.
"""
import json
import os
import sys
import time
import importlib.util

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchor_graph_experiments as A3

_s = importlib.util.spec_from_file_location("lv", os.path.join(os.path.dirname(os.path.abspath(__file__)), "locon_validate.py"))
lv = importlib.util.module_from_spec(_s); _s.loader.exec_module(lv)

PREP = "./work/run_v2/data/prep"
OUT = "./work/flip_pred/results_conc_v1"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5)
PIS = (0.7, 0.9)
SEEDS = range(5)
KNEG, POOL = 20, 0.05
DENSE_N = 2500


def lowest(M, k, n):
    if n <= DENSE_N:
        return eigh(M.toarray(), subset_by_index=[0, k - 1])
    ev, V = eigsh(M, k=k, which="SA", tol=1e-8, v0=np.random.RandomState(0).normal(size=n), maxiter=n * 20)
    o = np.argsort(ev)
    return ev[o], V[:, o]


def conc_constraints(y, pi, seed):
    """k_neg per node; errors drawn only from a hot pool of POOL*n nodes (same class), correct edges uniform."""
    n = len(y)
    rng = np.random.RandomState(seed)
    hot = np.zeros(n, bool)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        hot[rng.choice(ic, max(2, int(round(POOL * len(ic)))), replace=False)] = True
    n_corr = int(round(KNEG * pi)); n_err = KNEG - n_corr
    cols = np.empty((n, KNEG), dtype=np.int64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        pool_corr = np.flatnonzero(y != c)
        cd = pool_corr[A3.draw_distinct(rng, len(pool_corr), len(ic), n_corr)]
        pe = np.flatnonzero((y == c) & hot)
        ed = pe[rng.randint(0, len(pe), size=(len(ic), n_err))]
        same = ed == ic[:, None]
        while same.any():                      # no self-loops
            ed[same] = pe[rng.randint(0, len(pe), size=int(same.sum()))]
            same = ed == ic[:, None]
        cols[ic] = np.hstack([cd, ed])
    rows = np.repeat(np.arange(n), KNEG)
    cc = cols.ravel()
    assert not np.any(rows == cc)
    S = sp.csr_matrix((np.ones(n * KNEG), (rows, cc)), shape=(n, n))
    S = (0.5 * (S + S.T)).tocsr()
    err_rate = float((y[rows] == y[cc]).mean())
    deg = np.asarray((S > 0).sum(1)).ravel()
    return S, err_rate, lv.gini(np.bincount(np.concatenate([rows[y[rows] == y[cc]], cc[y[rows] == y[cc]]]), minlength=n))


def main():
    os.makedirs(OUT, exist_ok=True)
    names = sorted(os.listdir(PREP))
    total = len(names) * len(PIS) * len(SEEDS) * len(LAMS)
    done, t0 = 0, time.time()
    for d in names:
        meta = json.load(open(f"{PREP}/{d}/meta.json")); n, K, name = meta["n"], meta["K"], meta["name"]
        part = os.path.join(OUT, f"{d}__conc_v1.csv")
        if os.path.exists(part):
            done += len(PIS) * len(SEEDS) * len(LAMS)
            print(f"{name} done", flush=True)
            continue
        _, Xv, y, order, _ = lv.load_prep(f"{PREP}/{d}")
        r = np.repeat(np.arange(n), lv.KP)
        Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
        Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
        mu, V = lowest(Lp, K + 30, n)
        VK = V[:, :K]
        rows_out = []
        for seed in SEEDS:
            ari0 = ARI(y, KMeans(K, n_init=10, random_state=seed).fit_predict(lv.rownorm(VK)))
            for pi in PIS:
                S, er, gini_e = conc_constraints(y, pi, seed * 10 + 5)
                Nn = lv.norm_own(S)
                B = V.T @ (Nn @ V)
                for lam in LAMS:
                    M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                    ev, U = lowest(M, K + 1, n)
                    resid = float(np.linalg.norm(M @ U[:, :K] - U[:, :K] * ev[:K], axis=0).max())
                    z = KMeans(K, n_init=10, random_state=seed).fit_predict(lv.rownorm(U[:, :K]))
                    h, W = eigh(np.diag(mu) + lam * (np.eye(len(mu)) + B), subset_by_index=[0, K - 1])
                    rows_out.append(dict(dataset=name, n=n, K=K, seed=seed, pi=pi, geom="conc", lam=lam,
                                         err_rate=er, err_gini=gini_e, ari_njw=ari0, ari=ARI(y, z),
                                         lost_true=K - float(np.sum((VK.T @ U[:, :K]) ** 2)),
                                         lost_band30=K - float(np.sum(W[:K] ** 2)), eig_resid=resid))
                    done += 1
                el = time.time() - t0
                print(f"[{done}/{total}] {name} seed {seed} π={pi}  ETA {el / max(done, 1) * (total - done) / 60:.0f} min", flush=True)
            pd.DataFrame(rows_out).to_csv(part + ".tmp", index=False)
        os.replace(part + ".tmp", part)
    print("done", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
