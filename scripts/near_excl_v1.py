"""Overlap control: errors placed on the nearest same-class points that are not positive-graph (A+) neighbours (Near-x).
Same procedure as flip_pred_v1 (12 lambdas, 5 seeds, pi = 0.7/0.9, main operator L+ + lambda(I+N), full solve).
Also records the share of error edges that coincide with A+ for each placement (Near-a, Near-b, Rand, Near-x)."""
import importlib.util, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from threadpoolctl import threadpool_limits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchor_graph_experiments as A3
_s = importlib.util.spec_from_file_location("lv", os.path.join(os.path.dirname(os.path.abspath(__file__)), "locon_validate.py"))
lv = importlib.util.module_from_spec(_s); _s.loader.exec_module(lv)
PREP = "./work/run_v2/data/prep"; OUT = "./work/band_checks/near_excl_v1"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5); PIS = (0.7, 0.9); SEEDS = range(5); DENSE_N = 2500
def lowest(M, k, n, shift=True):
    if n <= DENSE_N:
        return eigh(M.toarray() if sp.issparse(M) else M, subset_by_index=[0, k - 1])
    v0 = np.random.RandomState(0).normal(size=n)
    if shift: ev, V = eigsh(M.tocsc(), k=k, sigma=-1e-3, which="LM", v0=v0)
    else: ev, V = eigsh(M, k=k, which="SA", tol=1e-8, v0=v0, maxiter=n * 20)
    o = np.argsort(ev); return ev[o], V[:, o]
def km(U, K, seed): return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(lv.rownorm(U))
def near_excl(X, y, Ap, m, extra=60):
    cand = A3.precompute_near(np.asarray(X, float), y, m + extra)
    Ab = (Ap > 0).tocsr(); out = np.empty((len(y), m), np.int64)
    for i in range(len(y)):
        nb = set(Ab.indices[Ab.indptr[i]:Ab.indptr[i + 1]])
        c = [j for j in cand[i] if j not in nb and j != i]
        c = (c + [c[-1]] * m)[:m] if c else [cand[i][-1]] * m
        out[i] = c[:m]
    return out
def overlap(S, Ap, y):
    S = sp.coo_matrix(S); same = (y[S.row] == y[S.col]) & (S.row != S.col)
    Ab = (Ap > 0).tocsr(); r, c = S.row[same], S.col[same]
    return float(np.mean(np.asarray(Ab[r, c]).ravel() > 0)) if len(r) else np.nan
os.makedirs(OUT, exist_ok=True)
names = sorted(os.listdir(PREP)); t0 = time.time(); total = len(names) * len(SEEDS) * len(PIS) * len(LAMS); done = 0
with threadpool_limits(1):
    for d in names:
        f = os.path.join(OUT, f"{d}.csv")
        if os.path.exists(f): done += len(SEEDS) * len(PIS) * len(LAMS); continue
        meta = json.load(open(os.path.join(PREP, d, "meta.json"))); n, K, name = meta["n"], meta["K"], meta["name"]
        _, Xv, y, order, _ = lv.load_prep(os.path.join(PREP, d))
        r = np.repeat(np.arange(n), lv.KP)
        Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
        Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
        mu, V = lowest(Lp, K, n); VK = V[:, :K]
        near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
        near_b = A3.precompute_near(lv.rownorm(VK), y, 6)
        near_x = near_excl(Xv, y, Ap, 6)
        rows = []
        for seed in SEEDS:
            ari0 = ARI(y, km(VK, K, seed))
            for pi in PIS:
                ov = {}
                for gi, g in enumerate(("near_a", "near_b", "rand")):
                    ov[g] = overlap(A3.build_constraints(y, pi, g, {"near_a": near_a, "near_b": near_b}.get(g), seed * 10 + gi + 1)[0], Ap, y)
                S = A3.build_constraints(y, pi, "near_a", near_x, seed * 10 + 4)[0]   # uses the near_a branch with the near_x neighbour list
                ov["near_x"] = overlap(S, Ap, y); Nn = lv.norm_own(S)
                for lam in LAMS:
                    M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                    ev, U = lowest(M, K + 1, n, shift=False); U = U[:, :K]
                    rows.append(dict(dataset=name, n=n, K=K, seed=seed, pi=pi, geom="near_x", lam=lam, ari_njw=ari0,
                                     ari=ARI(y, km(U, K, seed)), lost_true=K - float(np.sum((VK.T @ U) ** 2)),
                                     ov_near_a=ov["near_a"], ov_near_b=ov["near_b"], ov_rand=ov["rand"], ov_near_x=ov["near_x"]))
                    done += 1
                print(f"[{done}/{total}] {name} seed {seed} π={pi}  overlap a/b/rand/x = {ov['near_a']:.2f}/{ov['near_b']:.2f}/{ov['rand']:.2f}/{ov['near_x']:.2f}  elapsed {(time.time()-t0)/60:.1f} min", flush=True)
        pd.DataFrame(rows).to_csv(f, index=False)
print("done", flush=True)
