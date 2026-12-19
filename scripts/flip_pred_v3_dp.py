"""
flip_pred_v3_dp -- three additions, one pass over the 11 datasets:
  1. rand_dp: degree-preserving random placement. Error edges are rewired within each cluster
     keeping every node's out-degree AND in-degree of the directed error graph fixed, so the
     symmetrized weighted degree of every node is EXACTLY that of near_b. Only placement moves.
  2. ari_band30: K+30 band-model ARI for every run.
  3. timing: per run, t_full (full eigensolve) and t_band30/t_band100 (band build+solve);
     per dataset, t_pre (one-time eigenpairs of L+).
  4. degree stats per placement: post-symmetrization precision, unique edges, weighted-degree
     mean/SD/CV of the error graph and of the full negative graph, pos-neg edge overlap.
Protocol otherwise identical to flip_pred_v1 (same operator, lams, pis, seeds, kmeans).
"""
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
OUT = "./work/flip_pred/results_v3_dp"
LAMS = np.round(np.geomspace(0.005, 0.5, 12), 5)
PIS = (0.7, 0.9)
GEOMS = ("near_a", "near_b", "rand", "rand_dp")
SEEDS = range(5)
N_EXTRA = (30, 100)
DENSE_N = 2500
K_NEG = 20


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


def build_directed(y, pi, geom, near_idx, seed, dp_base=None):
    """Directed cannot-link targets, as A3.build_constraints, but returns (rows, cols) and the
    error part separately. geom == 'rand_dp': within each cluster, rewire dp_base's error targets
    keeping every node's error out-degree (= n_err) and error in-degree fixed."""
    n = len(y)
    rng = np.random.RandomState(seed)
    n_corr = int(round(K_NEG * pi)); n_err = K_NEG - n_corr
    cols = np.empty((n, K_NEG), dtype=np.int64)
    err_cols = np.empty((n, n_err), dtype=np.int64) if n_err else None
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        pool = np.flatnonzero(y != c)
        nc = len(ic)
        if len(pool) >= n_corr:
            pos = A3.draw_distinct(rng, len(pool), nc, n_corr)
        else:
            pos = rng.randint(0, len(pool), size=(nc, n_corr))
        cd = pool[pos]
        if n_err > 0:
            if geom in ("near_a", "near_b"):
                ed = near_idx[ic, :n_err]
            elif geom == "rand":
                if nc - 1 >= n_err:
                    p = A3.draw_distinct(rng, nc - 1, nc, n_err)
                else:
                    p = rng.randint(0, nc - 1, size=(nc, n_err))
                p = p + (p >= np.arange(nc)[:, None])
                ed = ic[p]
            else:  # rand_dp: rewire dp_base targets within this cluster, both degree sequences fixed
                base = dp_base[ic]                         # (nc, n_err) targets, all in ic
                tgt = base.ravel().copy()
                ok = False
                for _attempt in range(50):
                    rng.shuffle(tgt)
                    ed = tgt.reshape(nc, n_err).copy()
                    stuck = False
                    for _rep in range(20 * nc * n_err):
                        viol = None
                        strict = (nc - 1 >= n_err)   # tiny clusters: duplicates allowed, as in the original sampler
                        for r_i in range(nc):
                            row = ed[r_i]
                            if ic[r_i] in row:
                                viol = (r_i, int(np.flatnonzero(row == ic[r_i])[0])); break
                            if strict:
                                u, cnt = np.unique(row, return_counts=True)
                                if np.any(cnt > 1):
                                    dup = u[cnt > 1][0]
                                    viol = (r_i, int(np.flatnonzero(row == dup)[1])); break
                        if viol is None:
                            ok = True; break
                        r_i, k_i = viol; v = ed[r_i, k_i]; done_swap = False
                        for _try in range(400):
                            r_j = rng.randint(0, nc)
                            if r_j == r_i: continue
                            k_j = rng.randint(0, n_err)
                            w = ed[r_j, k_j]
                            if w == ic[r_i] or (strict and w in ed[r_i]): continue
                            if v == ic[r_j] or (strict and v in ed[r_j]): continue
                            ed[r_i, k_i], ed[r_j, k_j] = w, v; done_swap = True; break
                        if not done_swap:
                            stuck = True; break
                    if ok and not stuck:
                        break
                    tgt = base.ravel().copy()
                if not ok:
                    raise RuntimeError("rand_dp rewiring did not converge")
            cols[ic] = np.hstack([cd, ed]) if n_err else cd
            if n_err:
                err_cols[ic] = ed
        else:
            cols[ic] = cd
    rows = np.repeat(np.arange(n), K_NEG)
    cc = cols.ravel()
    assert not np.any(rows == cc)
    return rows, cc, err_cols


def stats_of(S, Ap, y, n):
    St = sp.triu(S, k=1).tocoo()
    deg = np.asarray(S.sum(axis=1)).ravel()
    cross = float(St.data[y[St.row] != y[St.col]].sum()) / float(St.data.sum())
    ov = sp.triu(S.multiply(Ap > 0), k=1).nnz / max(St.nnz, 1)
    return dict(uniq_edges=St.nnz, prec_sym=cross, deg_mean=float(deg.mean()),
                deg_sd=float(deg.std()), deg_cv=float(deg.std() / deg.mean()),
                posneg_overlap=float(ov))


def run_dataset(d, done, total, t_start, deg_rows):
    meta = json.load(open(os.path.join(PREP, d, "meta.json")))
    out = os.path.join(OUT, f"{d}__v3dp.csv")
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
    t0 = time.time()
    mu, V = lowest(Lp, Nmax, n)
    t_pre = time.time() - t0
    VK = V[:, :K]; U0 = lv.rownorm(VK)
    near_a = A3.precompute_near(np.asarray(Xv, float), y, 6)
    near_b = A3.precompute_near(U0, y, 6)
    rows_out = []
    for seed in SEEDS:
        ari0 = ARI(y, km(VK, K, seed))
        for pi in PIS:
            nb_err = None
            for gi, g in enumerate(GEOMS):
                sd = seed * 10 + {"near_a": 1, "near_b": 2, "rand": 3, "rand_dp": 3}[g]
                ni = {"near_a": near_a, "near_b": near_b}.get(g)
                rr, cc, ec = build_directed(y, pi, g, ni, sd, dp_base=nb_err)
                if g == "near_b":
                    nb_err = ec
                S_dir = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, n))
                S = (0.5 * (S_dir + S_dir.T)).tocsr()
                st = stats_of(S, Ap, y, n)
                # error-graph-only degree stats
                if ec is not None:
                    er = np.repeat(np.arange(n), ec.shape[1])
                    E_dir = sp.csr_matrix((np.ones(er.size), (er, ec.ravel())), shape=(n, n))
                    E = (0.5 * (E_dir + E_dir.T)).tocsr()
                    edeg = np.asarray(E.sum(axis=1)).ravel()
                    st.update(err_deg_sd=float(edeg.std()), err_deg_cv=float(edeg.std() / max(edeg.mean(), 1e-12)),
                              err_uniq=sp.triu(E, k=1).nnz)
                deg_rows.append(dict(dataset=name, seed=seed, pi=pi, geom=g, **st))
                Nn = lv.norm_own(S)
                B = V.T @ (Nn @ V)
                for lam in LAMS:
                    t1 = time.time()
                    M = (Lp + lam * (sp.eye(n, format="csr") + Nn)).tocsr()
                    ev, U = lowest(M, K + 1, n, shift=False)
                    U = U[:, :K]
                    t_full = time.time() - t1
                    rec = dict(dataset=name, n=n, K=K, seed=seed, pi=pi, geom=g, lam=lam, ari_njw=ari0,
                               ari=ARI(y, km(U, K, seed)), lost_true=K - float(np.sum((VK.T @ U) ** 2)),
                               t_full=t_full, t_pre=t_pre)
                    for ex in N_EXTRA:
                        Nb = min(Nmax, K + ex)
                        t2 = time.time()
                        H = np.diag(mu[:Nb]) + lam * (np.eye(Nb) + B[:Nb, :Nb])
                        h, W = eigh(H, subset_by_index=[0, K])
                        Wk = W[:, :K]
                        Up = V[:, :Nb] @ Wk
                        a_band = ARI(y, km(Up, K, seed))
                        rec[f"t_band{ex}"] = time.time() - t2
                        rec[f"lost_band{ex}"] = K - float(np.sum(Wk[:K] ** 2))
                        rec[f"ari_band{ex}"] = a_band
                    rows_out.append(rec)
                    done += 1
                el = time.time() - t_start
                print(f"[{done}/{total}] {name} seed {seed} π={pi} {g}  ETA {el / max(done, 1) * (total - done) / 60:.0f} min", flush=True)
        pd.DataFrame(rows_out).to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return done


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1].split(",")
    total = len(names) * len(PIS) * len(GEOMS) * len(SEEDS) * len(LAMS)
    done, t_start = 0, time.time()
    deg_rows = []
    with threadpool_limits(1):
        for d in names:
            done = run_dataset(d, done, total, t_start, deg_rows)
    if deg_rows:
        pd.DataFrame(deg_rows).to_csv(os.path.join(OUT, f"degree_stats_{'_'.join(names[:1])}.csv"), index=False)
    print("done", flush=True)
