"""
flip_pred_v2_indicator -- second attempt at a label-free benefit/harm signal.

Setup identical to flip_pred_v1 (same datasets, constraints, seeds, lambdas); no new full solves.
The truth (ari, ari_njw) is read from results_v1. Everything new is computed from the band model alone
(N = K+100 lowest eigenvectors of L+), so it is label-free:
  z0      : k-means on V_K (base partition)
  z_pred  : k-means on the band-predicted embedding V_N W_K at each lambda
  d_base  = 1 - ARI(z_pred, z0)                          departure from the base partition
  cut_within = of the negative-edge weight cut by z_pred, the share whose endpoints z0 puts in ONE cluster
               (cutting such an edge means satisfying a constraint that the base geometry calls erroneous)
  sep_gain  = mean SepGate separation (1-cos)/2 of negative edges in U_pred minus in U0
  gap_pred  = theta_{K+1} - theta_K of the band matrix
  lost_band = K - ||W_K[:K]||_F^2  (as in v1)
Scored against truth: Spearman of each indicator with (ari - ari_njw), sign agreement on cells with
|dARI| > 0.02, and a lambda-selection rule evaluated by regret against the oracle lambda.
"""
import glob
import importlib.util
import json
import os
import sys
import time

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
V1 = "./work/flip_pred/results_v1"
OUT = "./work/flip_pred/results_v2_indicator"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5)
PIS = (0.7, 0.9)
GEOMS = ("near_a", "near_b", "rand")
SEEDS = range(5)
NEX = 100
DENSE_N = 2500


def lowest(M, k, n):
    if n <= DENSE_N:
        return eigh(M.toarray(), subset_by_index=[0, k - 1])
    ev, V = eigsh(M.tocsc(), k=k, sigma=-1e-3, which="LM", v0=np.random.RandomState(0).normal(size=n))
    o = np.argsort(ev)
    return ev[o], V[:, o]


def km(U, K, seed):
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(lv.rownorm(U))


def sep_mean(U, ii, jj, w):
    Un = lv.rownorm(U)
    s = np.clip(0.5 * (1.0 - np.einsum("ij,ij->i", Un[ii], Un[jj])), 0.0, 1.0)
    return float(np.average(s, weights=w))


def run_dataset(d, done, total, t_start):
    meta = json.load(open(os.path.join(PREP, d, "meta.json")))
    n, K, name = meta["n"], meta["K"], meta["name"]
    out = os.path.join(OUT, f"{d}__ind_v2.csv")
    per = len(PIS) * len(GEOMS) * len(SEEDS) * len(LAMS)
    if os.path.exists(out):
        print(f"{name} done", flush=True)
        return done + per
    _, Xv, y, order, _ = lv.load_prep(os.path.join(PREP, d))
    r = np.repeat(np.arange(n), lv.KP)
    Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
    Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
    Nb = min(n - 1, K + NEX)
    mu, V = lowest(Lp, Nb, n)
    VK = V[:, :K]
    U0 = lv.rownorm(VK)
    near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
    near_b = A3.precompute_near(U0, y, 6)
    rows = []
    for seed in SEEDS:
        z0 = km(VK, K, seed)
        for pi in PIS:
            for gi, g in enumerate(GEOMS):
                S = A3.build_constraints(y, pi, g, {"near_a": near_a, "near_b": near_b}.get(g), seed * 10 + gi + 1)[0]
                St = sp.triu(S, k=1).tocoo()
                ii, jj, w = St.row, St.col, St.data.astype(float)
                within0 = z0[ii] == z0[jj]
                Nn = lv.norm_own(S)
                B = V.T @ (Nn @ V)
                sep0 = sep_mean(VK, ii, jj, w)
                for lam in LAMS:
                    H = np.diag(mu) + lam * (np.eye(Nb) + B)
                    h, W = eigh(H, subset_by_index=[0, min(K, Nb - 1)])
                    Wk = W[:, :K]
                    Up = V @ Wk
                    zp = km(Up, K, seed)
                    cutp = zp[ii] != zp[jj]
                    cw = float(w[cutp & within0].sum() / max(w[cutp].sum(), 1e-300))
                    rows.append(dict(dataset=name, n=n, K=K, seed=seed, pi=pi, geom=g, lam=lam,
                                     d_base=1.0 - ARI(z0, zp), cut_within=cw,
                                     cut_frac=float(w[cutp].sum() / w.sum()),
                                     within0_frac=float(w[within0].sum() / w.sum()),
                                     sep_gain=sep_mean(Up, ii, jj, w) - sep0,
                                     gap_pred=float(h[K] - h[K - 1]) if len(h) > K else np.nan,
                                     lost_band=K - float(np.sum(Wk[:K] ** 2))))
                    done += 1
                el = time.time() - t_start
                print(f"[{done}/{total}] {name} seed {seed} π={pi} {g}  ETA {el / max(done, 1) * (total - done) / 60:.0f} min", flush=True)
        pd.DataFrame(rows).to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return done


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sorted(os.path.basename(p).split("__")[0] for p in glob.glob(os.path.join(V1, "*__flip_pred_v1.csv")))
    total = len(names) * len(PIS) * len(GEOMS) * len(SEEDS) * len(LAMS)
    done, t_start = 0, time.time()
    with threadpool_limits(1):
        for d in names:
            done = run_dataset(d, done, total, t_start)
    print("done", flush=True)
