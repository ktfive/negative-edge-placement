"""
Cora / CiteSeer on the citation graph, restricted to the largest connected component (LCC), so that the
positive-graph embedding U0 is unique (one zero eigenvalue). Same design as run_citation_graphs.py
(other AI, 2026-12-14): A+ = undirected citation graph, L+ = I - D^-1/2 A D^-1/2, dense eigensolver,
Near-a = nearest same-class points in L2-normalised bag-of-words features, Near-b = nearest same-class
points in U0, Rand; k_neg = 20; pi in {0.7, 0.9}; lam in {0.05, 0.1}; seeds 0-4; Naive M_A, PathGuard,
SepGate, P2Sep, SPONGE_sym, Flexible CSP. Differences: LCC only; pickles read with an allow-list unpickler;
constraint sampler and near-neighbour search from anchor_graph_experiments.py (vectorised, same rules).
Observation run.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.preprocessing import normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchor_graph_experiments as A3

D = "./work/ext/cite/planetoid/ind."
OUT = "./work/citation_lcc/results"
ALLOW = {("collections", "defaultdict"), ("builtins", "list"), ("__builtin__", "list"), ("scipy.sparse.csr", "csr_matrix"),
         ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("copy_reg", "_reconstructor"),
         ("__builtin__", "object"), ("builtins", "object"), ("numpy.core.multiarray", "scalar")}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOW:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        module = {"scipy.sparse.csr": "scipy.sparse", "copy_reg": "copyreg", "__builtin__": "builtins"}.get(module, module)
        if module.startswith("numpy.core") and hasattr(np, "_core"):
            module = module.replace("numpy.core", "numpy._core")
        return super().find_class(module, name)


def load(ds):
    rd = lambda s: Safe(open(D + ds + "." + s, "rb"), encoding="latin1").load()
    allx, tx, ally, ty, graph = rd("allx"), rd("tx"), rd("ally"), rd("ty"), rd("graph")
    ti = np.loadtxt(D + ds + ".test.index", dtype=int)
    ts = np.sort(ti)
    if ds == "citeseer":   # isolated test nodes: extend to the full index range (Kipf & Welling's loader)
        full = np.arange(ti.min(), ti.max() + 1)
        txe = sp.lil_matrix((len(full), tx.shape[1])); txe[ts - ti.min(), :] = tx; tx = txe
        tye = np.zeros((len(full), ty.shape[1])); tye[ts - ti.min(), :] = ty; ty = tye
    X = sp.vstack((allx, tx)).tolil(); X[ti, :] = X[ts, :]
    L = np.vstack((ally, ty)); L[ti, :] = L[ts, :]
    n = L.shape[0]
    r = [u for u, vs in graph.items() for v in vs if u != v and u < n and v < n]
    c = [v for u, vs in graph.items() for v in vs if u != v and u < n and v < n]
    Ag = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); Ag = ((Ag + Ag.T) > 0).astype(float).tocsr()
    valid = np.flatnonzero(L.sum(1) > 0)
    Ag = Ag[valid][:, valid]; X = X.tocsr()[valid]; y = L[valid].argmax(1)
    nc, comp = connected_components(Ag, directed=False)
    keep = np.flatnonzero(comp == np.bincount(comp).argmax())
    return Ag[keep][:, keep].tocsr(), normalize(X[keep].toarray().astype(float)), y[keep], len(valid), nc


def embed(M, K, seed):
    ev, V = eigh(M, subset_by_index=[0, K])          # K+1 to record the gap
    U = V[:, :K] / np.maximum(np.linalg.norm(V[:, :K], axis=1, keepdims=True), 1e-12)
    z = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(U)
    res = float(np.max(np.linalg.norm(M @ V[:, :K] - V[:, :K] * ev[:K], axis=0)))
    return U, z, ev, res


def filt(S, An, U0, y, use_path, use_sep):
    St = sp.triu(S, k=1).tocoo(); ii, jj = St.row, St.col; w = St.data.astype(float).copy()
    if use_path and len(ii):
        w *= np.exp(-20.0 * np.asarray(An[ii].multiply(An[jj]).sum(axis=1)).ravel())
    if use_sep and len(ii):
        w *= np.clip(0.5 * (1.0 - np.einsum("ij,ij->i", U0[ii], U0[jj])), 0.0, 1.0) ** 2
    corr = y[ii] != y[jj]
    prec = float(w[corr].sum() / max(w.sum(), 1e-300))
    n = S.shape[0]
    Su = sp.csr_matrix((w, (ii, jj)), shape=(n, n)); Sf = (Su + Su.T).toarray()
    return np.diag(Sf.sum(1)) + Sf, prec


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds in ("cora", "citeseer"):
        Ag, X, y, n_valid, n_comp = load(ds)
        n, K = len(y), len(np.unique(y))
        d = np.asarray(Ag.sum(1)).ravel(); Dm = sp.diags(1.0 / np.sqrt(d))
        An = (Dm @ Ag @ Dm).tocsr(); Lp = np.eye(n) - An.toarray()
        near_a = A3.precompute_near(X, y, 6)
        base = dict(dataset=ds, n_lcc=n, n_valid=n_valid, components_full=n_comp, K=K, edges=int(Ag.nnz // 2))
        print(f"{ds}: LCC {n} of {n_valid} nodes ({n_comp} components in the full graph), K={K}", flush=True)
        for seed in range(5):
            t0 = time.time()
            U0, z0, ev0, res0 = embed(Lp, K, seed)
            nz = int(np.sum(np.abs(ev0) < 1e-8))
            rows.append(dict(base, seed=seed, method="NJW", err_geom="none", pi=np.nan, lam=0.0, ari=ARI(y, z0), nmi=NMI(y, z0),
                             zero_eigs_in_first_K1=nz, gap_K=float(ev0[K] - ev0[K - 1]), eig_resid=res0))
            near_b = A3.precompute_near(U0, y, 6)
            for pi in (0.7, 0.9):
                C = {g: A3.build_constraints(y, pi, g, nb, seed * 10 + k)[0]
                     for g, nb, k in (("near_a", near_a, 1), ("near_b", near_b, 2), ("rand", None, 3))}
                for m, g, pg, sg in (("Naive_MA_Near_a", "near_a", 0, 0), ("Naive_MA_Near_b", "near_b", 0, 0),
                                     ("Naive_MA_Rand", "rand", 0, 0), ("PathGuard-only", "rand", 1, 0),
                                     ("SepGate-only", "rand", 0, 1), ("P2Sep", "rand", 1, 1)):
                    Q, prec = filt(C[g], An, U0, y, pg, sg)
                    for lam in (0.05, 0.1):
                        _, z, ev, res = embed(Lp + lam * Q, K, seed)
                        rows.append(dict(base, seed=seed, method=m, err_geom=g, pi=pi, lam=lam, ari=ARI(y, z), nmi=NMI(y, z),
                                         filt_prec=prec, eig_resid=res))
                S = C["rand"].toarray()
                ds_ = np.maximum(S.sum(1), 1e-12); di = 1 / np.sqrt(ds_)
                Ln = np.eye(n) - (di[:, None] * S) * di[None, :]
                _, Vsp = eigh(Lp + 0.1 * np.eye(n), Ln + np.eye(n), subset_by_index=[0, K - 1])
                zsp = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Vsp / np.maximum(np.linalg.norm(Vsp, axis=1, keepdims=True), 1e-12))
                rows.append(dict(base, seed=seed, method="SPONGE_sym", err_geom="rand", pi=pi, lam=np.nan, ari=ARI(y, zsp), nmi=NMI(y, zsp)))
                dd = 1 / np.sqrt(d)
                Qt = -(dd[:, None] * S) * dd[None, :]
                beta = 1.1 * max(float(np.linalg.norm(Qt, ord=2)), 1e-8)
                _, Vc = eigh(Lp, Qt + beta * np.eye(n), subset_by_index=[0, K - 1])
                zc = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Vc / np.maximum(np.linalg.norm(Vc, axis=1, keepdims=True), 1e-12))
                rows.append(dict(base, seed=seed, method="Flexible_CSP", err_geom="rand", pi=pi, lam=np.nan, ari=ARI(y, zc), nmi=NMI(y, zc)))
            print(f"  [{seed + 1}/5] {ds} seed {seed}  NJW={ARI(y, z0):.4f}  zero eigs={nz}  gap={ev0[K] - ev0[K - 1]:.2e}  {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "citation_lcc_all_runs.csv"), index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
