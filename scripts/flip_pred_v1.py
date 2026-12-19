"""
flip_pred_v1 -- can the harm of a negative graph be predicted without solving the full problem and without labels?

Operator: M(lam) = L+ + lam (I + N),  N = D-^{-1/2} A- D-^{-1/2},  L+ from the symmetrised 10-NN graph.
Label-free predictors, both from the N lowest eigenpairs (mu, V_N) of L+ and the negative graph only:
  band   : H(lam) = diag(mu) + lam (I + V_N^T N V_N)  (N x N); its K lowest eigenvectors W give the predicted
           embedding V_N W and the predicted number of lost dimensions  K - ||W[:K,:]||_F^2.
  ledger : first-order lines. Cluster block diag(mu_1..K) + lam (I+B)[:K,:K]; competitor k>K: mu_k + lam (1+B_kk).
           Count competitors below the highest / second-highest cluster state.
Truth: K lowest eigenvectors U of M(lam); lost dimensions K - ||V_K^T U||_F^2; ARI after row-normalised k-means.
Labels are used only to (i) build the controlled constraint sets and (ii) score ARI.
Constraints: k_neg = 20 per node, pi in {0.7, 0.9} correct, errors Near-a (features) / Near-b (U0) / Rand
(sampler of anchor_graph_experiments.py). Seeds 0-4. 12 log-spaced lam in [0.005, 0.5].
"""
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
OUT = "./work/flip_pred/results_v1"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5)
PIS = (0.7, 0.9)
GEOMS = ("near_a", "near_b", "rand")
SEEDS = range(5)
N_EXTRA = (30, 100)          # band sizes K+30 and K+100
DENSE_N = 2500


def lowest(M, k, n, shift=True):
    if n <= DENSE_N:
        ev, V = eigh(M.toarray() if sp.issparse(M) else M, subset_by_index=[0, k - 1])
        return ev, V
    v0 = np.random.RandomState(0).normal(size=n)
    if shift:
        ev, V = eigsh(M.tocsc(), k=k, sigma=-1e-3, which="LM", v0=v0)
    else:
        ev, V = eigsh(M, k=k, which="SA", tol=1e-8, v0=v0, maxiter=n * 20)
    o = np.argsort(ev)
    return ev[o], V[:, o]


def km(U, K, seed):
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(lv.rownorm(U))


def run_dataset(d, done, total, t_start):
    meta = json.load(open(os.path.join(PREP, d, "meta.json")))
    out = os.path.join(OUT, f"{d}__flip_pred_v1.csv")
    n, K, name = meta["n"], meta["K"], meta["name"]
    per = len(PIS) * len(GEOMS) * len(SEEDS) * len(LAMS)
    if os.path.exists(out):
        print(f"{name} done", flush=True)
        return done + per
    _, Xv, y, order, _ = lv.load_prep(os.path.join(PREP, d))
    r = np.repeat(np.arange(n), lv.KP)
    Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
    Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
    Nmax = min(n - 1, K + max(N_EXTRA))
    mu, V = lowest(Lp, Nmax, n)
    VK = V[:, :K]
    U0 = lv.rownorm(VK)
    near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
    near_b = A3.precompute_near(U0, y, 6)
    rows = []
    for seed in SEEDS:
        ari0 = ARI(y, km(VK, K, seed))
        for pi in PIS:
            for gi, g in enumerate(GEOMS):
                S = A3.build_constraints(y, pi, g, {"near_a": near_a, "near_b": near_b}.get(g), seed * 10 + gi + 1)[0]
                Nn = lv.norm_own(S)
                B = V.T @ (Nn @ V)                         # Nmax x Nmax
                for lam in LAMS:
                    t0 = time.time()
                    M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                    ev, U = lowest(M, K + 1, n, shift=False)
                    U = U[:, :K]
                    resid = float(np.linalg.norm(M @ U - U * ev[:K], axis=0).max())
                    rec = dict(dataset=name, n=n, K=K, seed=seed, pi=pi, geom=g, lam=lam, ari_njw=ari0,
                               ari=ARI(y, km(U, K, seed)), lost_true=K - float(np.sum((VK.T @ U) ** 2)),
                               gap_plus=float(mu[K] - mu[K - 1]), mu_K=float(mu[K - 1]), mu_K1=float(mu[K]),
                               ev_K=float(ev[K - 1]), ev_K1=float(ev[K]), eig_resid=resid)
                    for ex in N_EXTRA:
                        Nb = min(Nmax, K + ex)
                        H = np.diag(mu[:Nb]) + lam * (np.eye(Nb) + B[:Nb, :Nb])
                        h, W = eigh(H, subset_by_index=[0, K])
                        Wk = W[:, :K]
                        Up = V[:, :Nb] @ Wk
                        rec[f"lost_band{ex}"] = K - float(np.sum(Wk[:K] ** 2))
                        rec[f"captured{ex}"] = float(np.sum((V[:, :Nb].T @ U) ** 2))      # of K
                        rec[f"sub_agree{ex}"] = float(np.sum((Up.T @ U) ** 2))            # of K
                        rec[f"evK_band{ex}"] = float(h[K - 1])
                        if ex == max(N_EXTRA):
                            rec["ari_band"] = ARI(y, km(Up, K, seed))
                    th = np.linalg.eigvalsh(np.diag(mu[:K]) + lam * (np.eye(K) + B[:K, :K]))
                    comp = mu[K:Nmax] + lam * (1.0 + np.diag(B)[K:Nmax])
                    rec["ledger_below_top"] = int(np.sum(comp < th[-1]))
                    rec["ledger_below_2nd"] = int(np.sum(comp < th[-2])) if K > 1 else 0
                    rec["t_s"] = time.time() - t0
                    rows.append(rec)
                    done += 1
                el = time.time() - t_start
                print(f"[{done}/{total}] {name} seed {seed} π={pi} {g}  ETA {el / max(done, 1) * (total - done) / 60:.0f} min", flush=True)
        pd.DataFrame(rows).to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return done


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1].split(",")
    total = len(names) * len(PIS) * len(GEOMS) * len(SEEDS) * len(LAMS)
    done, t_start = 0, time.time()
    with threadpool_limits(1):
        for d in names:
            done = run_dataset(d, done, total, t_start)
    print("done", flush=True)
