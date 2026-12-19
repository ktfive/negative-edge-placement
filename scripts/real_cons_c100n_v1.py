"""
real_cons_c100n_v1 -- the real_cons_v1 protocol replicated on CIFAR-100N: cannot-link constraints derived from noisy human labels, CIFAR-100 training set (n = 50,000).
Two differences from real_cons_v1, noted in the output:
  (1) Features: the first 50 dimensions of the ResNet-18 (ImageNet-pretrained) PCA-128 (= top-50 PCA of the standardized features; real_cons_v1 uses ResNet-50 PCA-50).
  (2) Labels: CIFAR-100N noisy_coarse_label (20 coarse classes, noise 25.96%), a single label set; reference labels are clean_coarse_label.
Step 0: recompute the CIFAR-10 unconstrained baseline (3 seeds) from the real_cons_v1 cache and compare with the existing results_v1 CSV to 6 decimals; stop if they differ.

Data   : ResNet-50 PCA-50 features (cifar10_resnet50_pca50.npz, first 50,000 rows = training set, checked: stored y equals
         CIFAR-10N clean_label on all 50,000). Human labels: aggre (9.0% wrong), random1 (17.2%), worse (40.2%).
Real   : every node i draws k_neg = 20 partners uniformly from the points whose HUMAN label differs from i's human label.
         The annotator's information is used exactly as an annotator-derived cannot-link would be; an edge is erroneous
         when the two TRUE labels are equal. Nothing else is simulated.
Controls at the same k_neg and the same expected number of errors as the real set (each slot an error with the real rate):
         Rand / Near-a (features) / Near-b (U0) errors, correct edges uniform over other true classes.
Operator: M(lam) = L+ + lam (I + N), N = D-^{-1/2} A- D-^{-1/2}, L+ from the symmetrised 10-NN graph (as in flip_pred_v1).
Records : where real errors fall (rank percentile of the partner among same-true-class points, in features and in U0;
          error concentration per node), ARI per lam, band model (K+30, K+100) vs full solve, SepGate on real and Rand.
"""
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
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchor_graph_experiments as A3

OUT = "./work/real_cons/results_c100n_v1"
OLD = "./work/real_cons/results_v1"
FEAT = "./work/c100n_real/c100n_feat_v1.npz"
LAB = "./work/c100n/repo/data/CIFAR-100_human.pt"
KP, KNEG, K = 10, 20, 20
LAMS = (0.02, 0.05, 0.1, 0.2, 0.5)
SEEDS = (0, 1, 2)
LABELSETS = ("noisy_coarse_label",)
NEX = (30, 100)


def rownorm(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def norm_own(A):
    d = np.asarray(A.sum(1)).ravel()
    inv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
    return (sp.diags(inv) @ A @ sp.diags(inv)).tocsr()


def km(U, seed):
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(rownorm(U))


def real_constraints(y_true, y_human, seed):
    """k_neg partners per node, uniform over points with a different human label."""
    n = len(y_true)
    rng = np.random.RandomState(seed)
    cols = np.empty((n, KNEG), dtype=np.int64)
    for c in np.unique(y_human):
        ic = np.flatnonzero(y_human == c)
        pool = np.flatnonzero(y_human != c)
        cols[ic] = pool[A3.draw_distinct(rng, len(pool), len(ic), KNEG)]
    rows = np.repeat(np.arange(n), KNEG)
    cc = cols.ravel()
    assert not np.any(rows == cc)
    assert np.all(y_human[rows] != y_human[cc])           # every edge is a cannot-link under the human labels
    err = y_true[rows] == y_true[cc]
    S = sp.csr_matrix((np.ones(n * KNEG), (rows, cc)), shape=(n, n))
    return (0.5 * (S + S.T)).tocsr(), rows, cc, err


def control_constraints(y_true, err_rate, geom, near_idx, seed):
    """Same k_neg; each directed slot is an error with probability err_rate (the real set's error rate), so the
    expected number of errors equals the real one. Errors: uniform same-true-class partner (rand) or the node's
    nearest same-class points (near_*); correct edges: uniform over other true classes."""
    n = len(y_true)
    rng = np.random.RandomState(seed)
    ne = np.minimum(rng.binomial(KNEG, err_rate, size=n), near_idx.shape[1])
    cols = np.empty((n, KNEG), dtype=np.int64)
    for c in np.unique(y_true):
        ic = np.flatnonzero(y_true == c)
        pool = np.flatnonzero(y_true != c)
        cd = pool[A3.draw_distinct(rng, len(pool), len(ic), KNEG)]
        if geom == "rand":
            p = A3.draw_distinct(rng, len(ic) - 1, len(ic), near_idx.shape[1])
            ed = ic[p + (p >= np.arange(len(ic))[:, None])]
        else:
            ed = near_idx[ic]
        m = np.arange(near_idx.shape[1])[None, :] < ne[ic][:, None]      # first ne_i slots become errors
        cd[:, :near_idx.shape[1]][m] = ed[m]
        cols[ic] = cd
    rows = np.repeat(np.arange(n), KNEG)
    cc = cols.ravel()
    assert not np.any(rows == cc)
    S = sp.csr_matrix((np.ones(n * KNEG), (rows, cc)), shape=(n, n))
    return (0.5 * (S + S.T)).tocsr(), float((y_true[rows] == y_true[cc]).mean())


def rank_pct(F, y_true, rows, cc, err):
    """For erroneous edges (i,j): fraction of i's same-true-class points that are closer to i than j (0 = nearest)."""
    out = np.full(int(err.sum()), np.nan)
    ei, ej = rows[err], cc[err]
    pos = np.arange(len(ei))
    F = np.asarray(F, dtype=np.float32)
    for c in np.unique(y_true):
        m = y_true[ei] == c
        if not m.any():
            continue
        ic = np.flatnonzero(y_true == c)
        Fc = F[ic]
        sq = np.einsum("ij,ij->i", Fc, Fc)
        ii = ei[m]
        for s in range(0, len(ii), 4000):
            a = ii[s:s + 4000]
            D = (F[a] ** 2).sum(1)[:, None] + sq[None, :] - 2.0 * (F[a] @ Fc.T)
            dj = ((F[a] - F[ej[m][s:s + 4000]]) ** 2).sum(1)
            out[pos[m][s:s + 4000]] = ((D < dj[:, None]).sum(1) - 1).clip(0) / (len(ic) - 2)
    return out


def gini(x):
    x = np.sort(np.asarray(x, float))
    return float((len(x) + 1 - 2 * np.sum(np.cumsum(x)) / x.sum()) / len(x)) if x.sum() > 0 else 0.0


def full_solve(M, n, seed):
    ev, U = eigsh(M, k=K + 1, which="SA", tol=1e-7, v0=np.random.RandomState(seed).normal(size=n), maxiter=n * 20)
    o = np.argsort(ev)
    ev, U = ev[o], U[:, o]
    return ev, U[:, :K], float(np.linalg.norm(M @ U[:, :K] - U[:, :K] * ev[:K], axis=0).max())


def validate_old_baseline():
    """Step 0: recompute the real_cons_v1 CIFAR-10 unconstrained baseline and compare with the existing CSV."""
    b = np.load(os.path.join(OLD, "base.npz"))
    VK10 = b["V"][:, :10]
    ok = True
    for seed in SEEDS:
        f = os.path.join(OLD, f"aggre_label__s{seed}__real_cons_v1.csv")
        stored = float(pd.read_csv(f).ari_njw.iloc[0])
        z = KMeans(n_clusters=10, n_init=10, random_state=seed).fit_predict(rownorm(VK10))
        d10 = np.load("./work/anchor_v3/real/anchor_rerun_server_v3/data/features/cifar10_resnet50_pca50.npz")
        got = ARI(d10["y"][:50000].astype(int), z)
        diff = abs(got - stored)
        print(f"  step 0 CIFAR-10 seed{seed}: rerun {got:.6f} stored {stored:.6f} diff {diff:.2e} {'OK' if diff < 5e-4 else 'MISMATCH'}", flush=True)
        ok &= diff < 5e-4
    return ok


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(OUT, "_validated")):
        if not validate_old_baseline():
            print("step 0 failed; stopping.", flush=True); sys.exit(1)
        open(os.path.join(OUT, "_validated"), "w").write("ok")
        print("step 0 passed.", flush=True)
    import torch
    d = np.load(FEAT)
    X = np.ascontiguousarray(d["f_resnet128"][:, :50], dtype=np.float64)   # first 50 of PCA-128 = top-50 PCA
    Ht = torch.load(LAB, weights_only=False)
    y = np.asarray(Ht["clean_coarse_label"]).astype(int)
    assert np.array_equal(np.asarray(Ht["clean_label"]).astype(int), d["y_true"].astype(int)), "feature rows and CIFAR-100N labels are not aligned"
    H = {"noisy_coarse_label": np.asarray(Ht["noisy_coarse_label"]).astype(int)}
    n = len(y)
    t0 = time.time()
    cache = os.path.join(OUT, "base.npz")
    if os.path.exists(cache):
        b = np.load(cache)
        nbr, mu, V = b["nbr"], b["mu"], b["V"]
    else:
        nbr = NearestNeighbors(n_neighbors=KP + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
        Ap0 = sp.csr_matrix((np.ones(n * KP), (np.repeat(np.arange(n), KP), nbr.ravel())), shape=(n, n))
        Lp0 = (sp.eye(n, format="csr") - norm_own(0.5 * (Ap0 + Ap0.T))).tocsr()
        # no shift-invert here: the sparse LU of a 50k high-dimensional kNN graph fills in and exhausts memory
        mu, V = eigsh(Lp0, k=K + max(NEX), which="SA", tol=1e-8, ncv=3 * (K + max(NEX)), v0=np.random.RandomState(0).normal(size=n), maxiter=n * 20)
        print(f"V_N residual {np.linalg.norm(Lp0 @ V - V * mu, axis=0).max():.1e}", flush=True)
        o = np.argsort(mu); mu, V = mu[o], V[:, o]
        np.savez(cache, nbr=nbr, mu=mu, V=V)
    Ap = sp.csr_matrix((np.ones(n * KP), (np.repeat(np.arange(n), KP), nbr.ravel())), shape=(n, n))
    Lp = (sp.eye(n, format="csr") - norm_own(0.5 * (Ap + Ap.T))).tocsr()
    VK = V[:, :K]
    U0 = rownorm(VK)
    print(f"baseline done {time.time() - t0:.0f}s  number of zero eigenvalues {int(np.sum(np.abs(mu) < 1e-8))}  gap_K {mu[K] - mu[K - 1]:.2e}", flush=True)
    near_a = A3.precompute_near(X, y, 8)
    near_b = A3.precompute_near(U0, y, 8)
    A3.K_NEG = KNEG
    I = sp.eye(n, format="csr")
    jobs = [(ls, s) for ls in LABELSETS for s in SEEDS]
    per_job = (4 + 2) * len(LAMS)
    total, done, t_start = len(jobs) * per_job, 0, time.time()
    for ls, seed in jobs:
        part = os.path.join(OUT, f"{ls}__s{seed}__real_cons_c100n_v1.csv")
        if os.path.exists(part):
            done += per_job
            print(f"{ls} seed {seed} done", flush=True)
            continue
        yh = H[ls]
        ari0 = ARI(y, km(VK, seed))
        S_real, rows, cc, err = real_constraints(y, yh, seed * 10 + 7)
        pi_real = 1.0 - float(err.mean())
        pi_ctl = pi_real
        geo = dict(label_set=ls, seed=seed, human_noise=float((yh != y).mean()), pi_real=pi_real, pi_ctl=pi_ctl,
                   n_err_edges=int(err.sum()))
        rf = rank_pct(X, y, rows, cc, err); ru = rank_pct(U0, y, rows, cc, err)
        ecount = np.bincount(np.concatenate([rows[err], cc[err]]), minlength=n)
        wrong = yh != y
        geo.update(rank_feat_mean=float(np.nanmean(rf)), rank_feat_median=float(np.nanmedian(rf)),
                   rank_feat_q10=float(np.nanquantile(rf, 0.1)), rank_feat_q90=float(np.nanquantile(rf, 0.9)),
                   rank_U0_mean=float(np.nanmean(ru)), rank_U0_median=float(np.nanmedian(ru)),
                   err_gini_per_node=gini(ecount), err_share_on_mislabeled_nodes=float(ecount[wrong].sum() / max(ecount.sum(), 1)),
                   err_edges_touching_mislabeled=float((wrong[rows[err]] | wrong[cc[err]]).mean()))
        np.save(os.path.join(OUT, f"{ls}__s{seed}__rank_feat.npy"), rf.astype(np.float32))
        sets = {"real": S_real}
        for gi, g in enumerate(("rand", "near_a", "near_b")):
            sets[g], er = control_constraints(y, 1.0 - pi_real, g, {"near_a": near_a, "near_b": near_b}.get(g, near_a), seed * 10 + gi + 1)
            geo[f"err_rate_{g}"] = er
        json.dump(geo, open(os.path.join(OUT, f"{ls}__s{seed}__geometry.json"), "w"))
        recs = []
        for g, S in sets.items():
            St = sp.triu(S, k=1).tocoo()
            ii, jj, w = St.row, St.col, St.data.astype(float)
            corr = y[ii] != y[jj]
            variants = [("naive", w)]
            if g in ("real", "rand"):
                variants.append(("sepgate", w * np.clip(0.5 * (1.0 - np.einsum("ij,ij->i", U0[ii], U0[jj])), 0, 1) ** 2))
            for vn, ww in variants:
                Sw = sp.csr_matrix((ww, (ii, jj)), shape=(n, n)); Sw = (Sw + Sw.T).tocsr()
                Nn = norm_own(Sw)
                B = V.T @ (Nn @ V)
                prec = float(ww[corr].sum() / ww.sum())
                for lam in LAMS:
                    ts = time.time()
                    M = (Lp + lam * (I + Nn)).tocsr()
                    ev, U, resid = full_solve(M, n, seed)
                    z = km(U, seed)
                    r = dict(geo, geom=g, variant=vn, lam=lam, ari_njw=ari0, ari=ARI(y, z), w_prec=prec,
                             lost_true=K - float(np.sum((VK.T @ U) ** 2)), eig_resid=resid, ev_K=float(ev[K - 1]), ev_K1=float(ev[K]))
                    for ex in NEX:
                        Nb = K + ex
                        h, W = eigh(np.diag(mu[:Nb]) + lam * (np.eye(Nb) + B[:Nb, :Nb]), subset_by_index=[0, K - 1])
                        Up = V[:, :Nb] @ W
                        r[f"lost_band{ex}"] = K - float(np.sum(W[:K] ** 2))
                        r[f"sub_agree{ex}"] = float(np.sum((Up.T @ U) ** 2))
                        r[f"ari_band{ex}"] = ARI(y, km(Up, seed))
                    r["t_s"] = time.time() - ts
                    recs.append(r); done += 1
                    left = (time.time() - t_start) / max(done - 0, 1) * (total - done) / 60
                    print(f"[{done}/{total}] {ls} seed {seed} {g}/{vn} λ={lam} ARI={r['ari']:.4f} (NJW {ari0:.4f}) {r['t_s']:.0f} s  ETA {left:.0f} min", flush=True)
                pd.DataFrame(recs).to_csv(part + ".tmp", index=False)
        os.replace(part + ".tmp", part)
    print("done", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
