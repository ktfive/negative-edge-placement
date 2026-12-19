"""All-correct control (precision pi = 1): the near-placement setting with no erroneous edges; pi = 1 is the only change.
Pipeline identical to flip_pred_v1: Ap = symmetrized 10-NN graph, Lp = I - D^{-1/2} A D^{-1/2} (own normalization),
constraints A3.build_constraints(y, pi, geom, near, seed*10+1) (k_neg = 20 negative edges per point),
operator M = Lp + lambda (I + N_own(S)), lowest K eigenvectors, row normalization, k-means, ARI.
Step 0 (check): recompute Ecoli and Glass, seeds 0-1, pi = 0.7, near_a, all 12 lambdas, and compare with the
  existing results_v1 CSV to 4 decimals; stop if they differ.
Step 1: pi = 1.0, 11 datasets x 5 seeds x 12 lambdas (geom has no effect; near_a seeding is reused).
Output results_pi1/<ds>__pi1_v1.csv; resumable."""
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

PREP = "./work/run_v2/data/prep"
OLD = "./work/flip_pred/results_v1"
OUT = "./work/flip_pred/results_pi1"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5)
SEEDS = range(5); DENSE_N = 2500

def lowest(M, k, n, shift=True):
    if n <= DENSE_N:
        return eigh(M.toarray() if sp.issparse(M) else M, subset_by_index=[0, k - 1])
    v0 = np.random.RandomState(0).normal(size=n)
    if shift: ev, V = eigsh(M.tocsc(), k=k, sigma=-1e-3, which="LM", v0=v0)
    else: ev, V = eigsh(M, k=k, which="SA", tol=1e-8, v0=v0, maxiter=n * 20)
    o = np.argsort(ev); return ev[o], V[:, o]

def km(U, K, seed):
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(lv.rownorm(U))

def setup(d):
    meta = json.load(open(os.path.join(PREP, d, "meta.json")))
    n, K, name = meta["n"], meta["K"], meta["name"]
    _, Xv, y, order, _ = lv.load_prep(os.path.join(PREP, d))
    r = np.repeat(np.arange(n), lv.KP)
    Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
    Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
    mu, V = lowest(Lp, K + 1, n)
    VK = V[:, :K]
    return n, K, name, Xv, y, Lp, VK

def solve_cells(y, Lp, VK, K, S, seed, lams):
    Nn = lv.norm_own(S); out = []
    for lam in lams:
        M = (Lp + lam * (sp.eye(Lp.shape[0], format="csr") + Nn)).tocsr()
        ev, U = lowest(M, K + 1, Lp.shape[0], shift=False); U = U[:, :K]
        out.append((lam, ARI(y, km(U, K, seed)), K - float(np.sum((VK.T @ U) ** 2))))
    return out

def validate():
    print("== step 0: check against the main results (Ecoli, Glass; seeds 0-1; pi=0.7 near_a; 12 lambdas) ==", flush=True)
    ok = True
    for d in ["Ecoli", "Glass"]:
        n, K, name, Xv, y, Lp, VK = setup(d)
        near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
        old = pd.read_csv(os.path.join(OLD, f"{d}__flip_pred_v1.csv"))
        for seed in [0, 1]:
            S = A3.build_constraints(y, 0.7, "near_a", near_a, seed * 10 + 1)[0]
            cells = solve_cells(y, Lp, VK, K, S, seed, LAMS)
            o = old[(old.seed == seed) & (old.pi == 0.7) & (old.geom == "near_a")].sort_values("lam")
            for (lam, ari, lost), (_, row) in zip(cells, o.iterrows()):
                diff = abs(ari - row.ari)
                flag = "OK" if diff < 5e-4 else "MISMATCH"
                if diff >= 5e-4: ok = False
                print(f"  {name} seed{seed} λ={lam:<8} rerun {ari:.6f} stored {row.ari:.6f} diff {diff:.2e} {flag}", flush=True)
    return ok

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with threadpool_limits(2):
        vflag = os.path.join(OUT, "_validated")
        if not os.path.exists(vflag):
            if not validate():
                print("check failed; stopping.", flush=True); sys.exit(1)
            open(vflag, "w").write("ok")
            print("check passed; starting pi=1.", flush=True)
        names = sorted(os.listdir(PREP)); t0 = time.time()
        for di, d in enumerate(names):
            f = os.path.join(OUT, f"{d}__pi1_v1.csv")
            if os.path.exists(f):
                print(f"{d} done", flush=True); continue
            n, K, name, Xv, y, Lp, VK = setup(d)
            near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
            rows = []
            for seed in SEEDS:
                ari0 = ARI(y, km(VK, K, seed))
                S, corr, err, prec, _ = A3.build_constraints(y, 1.0, "near_a", near_a, seed * 10 + 1)
                assert err == 0 and prec == 1.0
                for lam, ari, lost in solve_cells(y, Lp, VK, K, S, seed, LAMS):
                    rows.append(dict(dataset=name, n=n, K=K, seed=seed, pi=1.0, lam=lam,
                                     ari_njw=ari0, ari=ari, lost_true=lost, n_edges=int(corr)))
                print(f"[{di+1}/{len(names)}] {name} seed {seed} done, elapsed {(time.time()-t0)/60:.1f} min", flush=True)
            pd.DataFrame(rows).to_csv(f, index=False)
    print("all done", flush=True)
