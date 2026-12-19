"""SepGate versus a random-forest consistency filter (Zhu et al.-style) on a small table. Placements near_a and rand, pi = 0.7,
conditions {no filter (reuses the main table), consistency filter, SepGate}; same constraints (same seeding), same 12 lambdas, same metrics.
Consistency filter (random-forest hyperparameters are chosen here; they are not fixed by the original description):
  z = [|xi - xj|, (xi + xj)/2]; ML = 1, CL = 0; RF with 500 trees, max_features = sqrt, bootstrap;
  leaf co-occurrence A; rho_i = 1 / sum over same-label j of A_ij^2; xi = (rho - median)/median within each label group;
  the 50% of CL with the highest xi are dropped.
  ML generation: random pairs with the same true label drawn from the same data, as many as CL; used for scoring only, never executed.
  Large datasets (CL > 30000): the forest training set and the rho reference set are each a random subset of 30000 (recorded in the output); the rest is unchanged.
SepGate (the use_sep branch of anchor_graph_experiments.filter_anchor):
  w *= clip(0.5 (1 - cos(U0_i, U0_j)), 0, 1)^2, U0 = rownorm(VK). Edges are reweighted, not deleted;
  the dropped share is measured in weight: 1 - (filtered total weight / original total weight); the error share is also weight-based.
Output results_zhufilt/<ds>__zhufilt_v1.csv; resumable (per dataset)."""
import importlib.util, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score as ARI
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchor_graph_experiments as A3
_s = importlib.util.spec_from_file_location("lv", os.path.join(os.path.dirname(os.path.abspath(__file__)), "locon_validate.py"))
lv = importlib.util.module_from_spec(_s); _s.loader.exec_module(lv)

PREP = "./work/run_v2/data/prep"
OUT = "./work/flip_pred/results_zhufilt"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5)
SEEDS = range(5); GEOMS = ("near_a", "rand"); PI = 0.7
DENSE_N = 2500; CAP = 30000; NTREE = 500

def lowest(M, k, n, shift=True):
    if n <= DENSE_N:
        return eigh(M.toarray() if sp.issparse(M) else M, subset_by_index=[0, k - 1])
    v0 = np.random.RandomState(0).normal(size=n)
    if shift: ev, V = eigsh(M.tocsc(), k=k, sigma=-1e-3, which="LM", v0=v0)
    else: ev, V = eigsh(M, k=k, which="SA", tol=1e-8, v0=v0, maxiter=n * 20)
    o = np.argsort(ev); return ev[o], V[:, o]

def km(U, K, seed):
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(lv.rownorm(U))

def edges_of(S):
    St = sp.triu(S, k=1).tocoo()
    return St.row.astype(np.int64), St.col.astype(np.int64), St.data.astype(float)

def zhu_drop(Xv, y, ii, jj, seed):
    """Returns the boolean mask of edges to drop, the error share among dropped edges, and whether subsampling was used."""
    rng = np.random.RandomState(seed)
    ncl = len(ii)
    mlr = rng.randint(0, len(y), size=int(ncl * 2.5)); mlc = rng.randint(0, len(y), size=int(ncl * 2.5))
    keep = (y[mlr] == y[mlc]) & (mlr != mlc)
    mlr, mlc = mlr[keep][:ncl], mlc[keep][:ncl]
    X = np.asarray(Xv, float)
    Zc = np.hstack([np.abs(X[ii] - X[jj]), 0.5 * (X[ii] + X[jj])])
    Zm = np.hstack([np.abs(X[mlr] - X[mlc]), 0.5 * (X[mlr] + X[mlc])])
    sub = ncl > CAP
    tr_c = rng.choice(ncl, min(ncl, CAP), replace=False)
    tr_m = rng.choice(len(mlr), min(len(mlr), CAP), replace=False)
    Ztr = np.vstack([Zm[tr_m], Zc[tr_c]]); Ytr = np.r_[np.ones(len(tr_m), int), np.zeros(len(tr_c), int)]
    rf = RandomForestClassifier(n_estimators=NTREE, max_features="sqrt", bootstrap=True, n_jobs=2, random_state=seed)
    rf.fit(Ztr, Ytr)
    # blockwise computation (avoids expanding the whole one-hot at once; large datasets would run out of memory):
    # reference set (same-label set for rho) = the CL subset used for training, as in the original setting
    ref_rows = tr_c if sub else np.arange(ncl)
    lv_ref = rf.apply(Zc[ref_rows]).astype(np.int32)
    T = lv_ref.shape[1]
    mx = lv_ref.max(0).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(mx + 1)[:-1]])
    width = int(off[-1] + mx[-1] + 1)
    def hot(L):
        L = np.clip(L, 0, mx[None, :])                       # clip leaf indices unseen in the reference set into range
        cols = (L + off[None, :]).ravel()
        rows = np.repeat(np.arange(len(L)), T)
        return sp.csr_matrix((np.ones(len(L) * T, np.float32), (rows, cols)), shape=(len(L), width))
    Hr = hot(lv_ref)
    rho = np.empty(ncl)
    step = 1000
    for s0 in range(0, ncl, step):
        Lb = rf.apply(Zc[s0:s0 + step]).astype(np.int32)
        Sblk = (hot(Lb) @ Hr.T)
        Sblk.data = (Sblk.data / T) ** 2
        rho[s0:s0 + step] = 1.0 / np.maximum(np.asarray(Sblk.sum(1)).ravel(), 1e-12)
        del Sblk, Lb
    med = np.median(rho); xi = (rho - med) / med
    thr = np.median(xi)
    return xi > thr, sub

def run_ds(d, t0):
    meta = json.load(open(os.path.join(PREP, d, "meta.json")))
    n, K, name = meta["n"], meta["K"], meta["name"]
    _, Xv, y, order, _ = lv.load_prep(os.path.join(PREP, d))
    r = np.repeat(np.arange(n), lv.KP)
    Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
    Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
    mu, V = lowest(Lp, K + 1, n); VK = V[:, :K]; U0 = lv.rownorm(VK)
    near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
    rows = []
    for seed in SEEDS:
        ari0 = ARI(y, km(VK, K, seed))
        for gi, g in enumerate(GEOMS):
            gidx = {"near_a": 1, "near_b": 2, "rand": 3}[g]
            S = A3.build_constraints(y, PI, g, near_a if g == "near_a" else None, seed * 10 + gidx)[0]
            ii, jj, w = edges_of(S)
            err = (y[ii] == y[jj])
            for cond in ["zhu", "sep"]:
                if cond == "zhu":
                    drop, sub = zhu_drop(Xv, y, ii, jj, seed)
                    w2 = w.copy(); w2[drop] = 0.0
                    drop_frac = float(drop.mean()); err_in_drop = float(err[drop].mean()) if drop.any() else np.nan
                else:
                    cos = np.einsum("ij,ij->i", U0[ii], U0[jj])
                    sep = np.clip(0.5 * (1.0 - cos), 0.0, 1.0)
                    w2 = w * sep ** 2; sub = False
                    rm = w - w2
                    drop_frac = float(rm.sum() / w.sum()); err_in_drop = float(rm[err].sum() / rm.sum()) if rm.sum() > 0 else np.nan
                Su = sp.csr_matrix((w2, (ii, jj)), shape=(n, n)); Sf = (Su + Su.T).tocsr()
                Nn = lv.norm_own(Sf)
                for lam in LAMS:
                    M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                    ev, U = lowest(M, K + 1, n, shift=False); U = U[:, :K]
                    rows.append(dict(dataset=name, n=n, K=K, seed=seed, pi=PI, geom=g, cond=cond, lam=lam,
                                     ari_njw=ari0, ari=ARI(y, km(U, K, seed)),
                                     lost_true=K - float(np.sum((VK.T @ U) ** 2)),
                                     drop_frac=round(drop_frac, 4), err_in_drop=round(err_in_drop, 4), subsampled=bool(sub)))
            print(f"{name} seed {seed} {g} done, elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    return rows

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sorted(os.listdir(PREP)); t0 = time.time()
    with threadpool_limits(2):
        for d in names:
            f = os.path.join(OUT, f"{d}__zhufilt_v1.csv")
            if os.path.exists(f):
                print(f"{d} done", flush=True); continue
            pd.DataFrame(run_ds(d, t0)).to_csv(f, index=False)
    print("all done", flush=True)
