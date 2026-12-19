#!/usr/bin/env python3
"""LoCoN v2 validation suite.

Parts
  dev      : datasets bundled with scikit-learn / generated offline (used while designing v2)
  heldout  : datasets never used while designing v2 (OpenML, large-scale, vision features, MNIST-70k)

Methods compared on the same positive graph, NJW embedding and voting views
  NJW                 unconstrained baseline
  CON / FAR / BAND    the label-free negative rules, operator M = L+ + lam (I + N_own)
  ORIG                the unified scoring (annulus, cosine gate, own-degree norm)
  ORIG*               ORIG with lambda* = clip(gap/||Q||, .04, .10)
  V2                  confidence-respecting gate + degree-regularized normalization
  +TP                 trivial-preserving embedding: U = [t, bottom K-1 eigvecs of P M P]
  SPONGE+CON          SPONGE_sym (tau- = 0.1, tau+ = 1) on the CON graph (small n only)
Also: 2x2 factorial (correct/error edge geometry) with eviction diagnostics, unknown-K, MNIST-70k.
"""
import argparse
import json
import os
import resource
import shutil
import sys
import tarfile
import time
import traceback
import urllib.request
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

warnings.filterwarnings("ignore")
VERSION = "locon_v2_validate v3 (2026-12-13, +LoCoN-Guard spec & release)"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RES = os.path.join(HERE, "results")
PARTS = os.path.join(RES, "parts")
KP, KN, ETA, TAU = 10, 30, 1.5, 30.0
SIGMA = -1e-3
LAMS_SMALL = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
LAMS_LARGE = [0.05, 0.1]
FAC_LAMS = [0.1, 0.5, 1.0]
FAC_PIS = [0.5, 0.7, 0.9, 1.0]
SMALL_N = 3000
BIG_N = 20000


# ----------------------------------------------------------------------------- utilities
def say(msg):
    print(msg, flush=True)


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def rownorm(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((n + 1 - 2 * np.sum(np.cumsum(x)) / x.sum()) / n)


# ----------------------------------------------------------------------------- datasets
def dev_datasets():
    from sklearn import datasets as D
    out = [("Iris", *D.load_iris(return_X_y=True), 3, "real_small"),
           ("Wine", *D.load_wine(return_X_y=True), 3, "real_small"),
           ("Breast Cancer", *D.load_breast_cancer(return_X_y=True), 2, "real_small"),
           ("Digits", *D.load_digits(return_X_y=True), 10, "real_small")]
    for s in (1.0, 2.0, 3.0):
        X, y = D.make_blobs(n_samples=500, n_features=8, centers=4, cluster_std=s, random_state=42)
        out.append((f"Blobs {int(s)}", X, y, 4, "synth"))
    for nz in (0.05, 0.15, 0.25):
        X, y = D.make_moons(n_samples=500, noise=nz, random_state=42)
        out.append((f"Moons {nz}", X, y, 2, "synth"))
    for nz in (0.05, 0.15, 0.25):
        X, y = D.make_circles(n_samples=500, noise=nz, random_state=42)
        out.append((f"Circles {nz}", X, y, 2, "synth"))
    X, y = D.make_blobs(n_samples=500, centers=3, random_state=170)
    out.append(("Aniso", X @ np.array([[0.6, -0.6], [-0.4, 0.8]]), y, 3, "stress"))
    X, y = D.make_blobs(n_samples=500, cluster_std=[1.0, 2.5, 0.5], random_state=170)
    out.append(("Varied", X, y, 3, "stress"))
    X, y = D.make_blobs(n_samples=500, n_features=2, centers=4, random_state=7)
    out.append(("Blobs+noise", np.hstack([X, np.random.RandomState(7).normal(size=(500, 6))]), y, 4, "stress"))
    try:
        from mlxtend.data import mnist_data
        Xm, ym = mnist_data()
        out.append(("MNIST-5k", Xm.astype(float), ym, 10, "large"))
    except Exception:
        pass
    return [dict(name=a, X=np.asarray(X, float), y=np.asarray(y), K=K, group=g, kind="tabular") for a, X, y, K, g in out]


def openml_load(**kw):
    from sklearn.datasets import fetch_openml
    from sklearn.preprocessing import LabelEncoder
    ds = fetch_openml(**kw, as_frame=True, parser="auto", data_home=os.path.join(DATA, "openml"))
    X = ds.data.select_dtypes(include=[np.number]).dropna(axis=1).to_numpy(dtype=float)
    y = LabelEncoder().fit_transform(ds.target.astype(str))
    return X, y


def heldout_datasets():
    specs = [("Seeds", {"name": "seeds", "version": 1}, "real_small"),
             ("Glass", {"data_id": 41}, "real_small"),
             ("Ionosphere", {"data_id": 59}, "real_small"),
             ("Vehicle", {"data_id": 54}, "real_small"),
             ("Segmentation", {"data_id": 36}, "real_small"),
             ("Yeast", {"data_id": 181}, "real_small"),
             ("Sonar", {"data_id": 40}, "real_small"),
             ("Ecoli", {"data_id": 39}, "real_small"),
             ("Optdigits", {"data_id": 28}, "large"),
             ("Satimage", {"data_id": 182}, "large"),
             ("Pendigits", {"data_id": 32}, "large"),
             ("Letter-5k", {"data_id": 6}, "large")]
    out, failed = [], []
    for i, (name, kw, grp) in enumerate(specs, 1):
        say(f"  [{i}/{len(specs)}] downloading {name}")
        try:
            X, y = openml_load(**kw)
            if name == "Letter-5k":
                from sklearn.model_selection import StratifiedShuffleSplit
                idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=5000, random_state=0).split(X, y))
                X, y = X[idx], y[idx]
            out.append(dict(name=name, X=X, y=y, K=len(np.unique(y)), group=grp, kind="tabular"))
        except Exception as e:
            failed.append((name, repr(e)))
            say(f"    download failed, skipped: {e!r}")
    for name, fn in (("Imagenette-R50", "imagenette.npz"), ("Flowers102-R50", "flowers.npz")):
        p = os.path.join(DATA, "features", fn)
        if os.path.exists(p):
            z = np.load(p)
            out.append(dict(name=name, X=z["X"].astype(float), y=z["y"], K=len(np.unique(z["y"])), group="vision", kind="vision"))
        else:
            failed.append((name, "feature file missing"))
    return out, failed


# ----------------------------------------------------------------------------- preparation cache
def prepare(ds):
    """Standardize (or L2-normalize vision features), cache neighbour order and Ward labels."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.decomposition import PCA
    from sklearn.metrics import pairwise_distances
    from sklearn.preprocessing import StandardScaler, normalize
    d = os.path.join(DATA, "prep", slug(ds["name"]))
    meta_p = os.path.join(d, "meta.json")
    if os.path.exists(meta_p):
        return d
    os.makedirs(d, exist_ok=True)
    X = ds["X"]
    Xs = normalize(X, norm="l2") if ds["kind"] == "vision" else StandardScaler().fit_transform(X)
    n, dim = Xs.shape
    Xv = PCA(n_components=64, random_state=0).fit_transform(Xs) if dim > 128 else Xs
    order = np.empty((n, n - 1), dtype=np.int32)
    B = 512
    for a in range(0, n, B):
        b = min(n, a + B)
        D = pairwise_distances(Xs[a:b], Xs)
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        order[a:b] = np.argsort(D, axis=1, kind="stable")[:, : n - 1].astype(np.int32)
    ward = AgglomerativeClustering(n_clusters=ds["K"], linkage="ward").fit_predict(Xv)
    np.save(os.path.join(d, "Xv.npy"), Xv)
    np.save(os.path.join(d, "X.npy"), Xs)
    np.save(os.path.join(d, "y.npy"), np.asarray(ds["y"]))
    np.save(os.path.join(d, "order.npy"), order)
    np.save(os.path.join(d, "ward.npy"), ward)
    json.dump(dict(name=ds["name"], K=int(ds["K"]), group=ds["group"], n=int(n), d=int(dim)), open(meta_p, "w"))
    return d


# ----------------------------------------------------------------------------- linear algebra
def sym(r, c, w, n):
    from scipy.sparse import csr_matrix
    A = csr_matrix((np.asarray(w, float), (np.asarray(r), np.asarray(c))), shape=(n, n))
    return 0.5 * (A + A.T)


def norm_own(A):
    from scipy.sparse import diags
    d = np.asarray(A.sum(1)).ravel()
    inv = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
    return (diags(inv) @ A @ diags(inv)).tocsr()


def norm_reg(A, tau):
    from scipy.sparse import diags
    d = np.asarray(A.sum(1)).ravel()
    inv = 1 / np.sqrt(d + tau)
    return (diags(inv) @ A @ diags(inv)).tocsr()


def eig_std(M, k, seed, n):
    """k smallest eigenpairs of sparse symmetric PSD M (dense for small n, shift-invert otherwise)."""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh
    if n <= 400:
        ev, V = eigh(M.toarray(), subset_by_index=[0, k - 1])
        return ev, V
    if n > BIG_N:
        ev, V = eigsh(M, k=k, which="SA", tol=1e-6, v0=np.random.RandomState(seed).normal(size=n), maxiter=n * 20)
    else:
        ev, V = eigsh(M, k=k, sigma=SIGMA, which="LM", v0=np.random.RandomState(seed).normal(size=n))
    o = np.argsort(ev)
    return ev[o], V[:, o]


def eig_tp(M, t, K, seed, n):
    """Trivial-preserving embedding: [t, K-1 lowest eigvecs of P M P orthogonal to t]."""
    from scipy.linalg import eigh
    from scipy.sparse import eye
    from scipy.sparse.linalg import LinearOperator, eigsh, splu
    k = K + 1
    a = M @ t
    c = float(t @ a)

    def mv(x):
        x = np.asarray(x).ravel()
        px = x - t * (t @ x)
        y = M @ px
        return y - t * (t @ y)

    if n <= 400:
        P = np.eye(n) - np.outer(t, t)
        ev, V = eigh(P @ M.toarray() @ P, subset_by_index=[0, k - 1])
    elif n > BIG_N:
        op = LinearOperator((n, n), matvec=mv, dtype=float)
        ev, V = eigsh(op, k=k, which="SA", tol=1e-6, v0=np.random.RandomState(seed).normal(size=n), maxiter=n * 20)
    else:
        lu = splu((M - SIGMA * eye(n, format="csr")).tocsc())
        U = np.column_stack([t, a])
        Z = np.column_stack([lu.solve(U[:, 0]), lu.solve(U[:, 1])])
        Cinv = np.array([[0.0, -1.0], [-1.0, -c]])
        Sinv = np.linalg.inv(Cinv + U.T @ Z)

        def opinv(x):
            x = np.asarray(x).ravel()
            y = lu.solve(x)
            return y - Z @ (Sinv @ (Z.T @ x))
        op = LinearOperator((n, n), matvec=mv, dtype=float)
        oi = LinearOperator((n, n), matvec=opinv, dtype=float)
        ev, V = eigsh(op, k=k, sigma=SIGMA, which="LM", OPinv=oi, v0=np.random.RandomState(seed).normal(size=n))
    o = np.argsort(ev)
    V = V[:, o]
    drop = int(np.argmax(np.abs(t @ V)))
    keep = [j for j in range(V.shape[1]) if j != drop][: K - 1]
    W = V[:, keep] - np.outer(t, t @ V[:, keep])
    Q, _ = np.linalg.qr(np.column_stack([t, W]))
    return Q[:, :K]


def kmeans(U, K, seed):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(rownorm(U))


# ----------------------------------------------------------------------------- core pieces
def njw(order, n, K, seed):
    from scipy.sparse import eye
    from sklearn.cluster import KMeans
    r = np.repeat(np.arange(n), KP)
    Ap = sym(r, order[:, :KP].ravel(), np.ones(n * KP), n)
    dp = np.asarray(Ap.sum(1)).ravel()
    Lp = (eye(n, format="csr") - norm_own(Ap)).tocsr()
    ev, V = eig_std(Lp, K + 1, seed, n)
    U0 = rownorm(V[:, :K])
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(U0)
    z = km.labels_
    D2 = ((U0[:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1) if K > 1 else np.zeros((n, 1))
    s = np.sort(np.sqrt(np.maximum(D2, 0)), axis=1)
    m = (s[:, 1] - s[:, 0]) / np.maximum(s[:, 1] + s[:, 0], 1e-12) if K > 1 else np.ones(n)
    t = np.sqrt(dp) / np.linalg.norm(np.sqrt(dp))
    from scipy.sparse import diags
    P = (diags(1.0 / np.maximum(dp, 1e-12)) @ Ap).tocsr()   # random walk on A+ (for the v3 guard)
    return dict(Lp=Lp, P=P, ev=ev, U0=U0, z=z, m=m, t=t, gap=float(ev[K] - ev[K - 1]),
                mu_K=float(ev[K - 1]), mu_K1=float(ev[K]))


def views_for(Xv, ward, z, K, seed):
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Xv)
    gm = GaussianMixture(n_components=K, covariance_type="diag", random_state=seed).fit_predict(Xv)
    return (km, gm, ward, z)


def guard_vals(P, rows, C):
    """v3 Manifold-Path Guard: exp(-P3_ij / 0.005), P3 = (P^2 + P^3)/2 (random walk on A+)."""
    Pr2 = P[rows] @ P
    G = 0.5 * (Pr2 + Pr2 @ P)
    G = G.toarray()
    return np.exp(-np.take_along_axis(G, np.asarray(C), axis=1) / 0.005)


def v3_release(Xs, K, k_pos=10, k_neg=30, eta=1.5, tau_path=0.005, c_beta=4.0, r_min=0.0025):
    """Port of run_locon_guarded() in run_locon_v3_guard.py as released; same constants and steps.
    Returns (z_njw_localscaling, z_guard, lam_star)."""
    from scipy.linalg import eigh
    from scipy.sparse import csr_matrix, diags, eye
    from scipy.sparse.linalg import eigsh
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import NearestNeighbors

    def snl(A):  # sparse_norm_laplacian
        dd = np.asarray(A.sum(axis=1)).ravel()
        inv = np.zeros_like(dd); mk = dd > 0; inv[mk] = 1.0 / np.sqrt(dd[mk])
        Di = diags(inv)
        return eye(A.shape[0], format="csr") - Di @ A @ Di

    def sns(A):  # sparse_norm_signless
        dd = np.asarray(A.sum(axis=1)).ravel()
        inv = np.zeros_like(dd); mk = dd > 0; inv[mk] = 1.0 / np.sqrt(dd[mk])
        Di = diags(inv)
        return eye(A.shape[0], format="csr") + Di @ A @ Di

    def embed_with_gap(M, K):
        n = M.shape[0]
        if n <= 1200:
            evals, evecs = eigh(M.toarray(), subset_by_index=[0, min(K, n - 1)])
            U = evecs[:, :K]
            gap = float(max(evals[K] - evals[K - 1], 0.0)) if len(evals) > K else 0.0
        else:
            evals, evecs = eigsh(M, k=K + 1, which="SA", tol=1e-4)
            o = np.argsort(evals); evals = evals[o]; U = evecs[:, o[:K]]
            gap = float(max(evals[K] - evals[K - 1], 0.0))
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        return U, gap

    n = Xs.shape[0]
    B = min(n - 1, max(k_pos + k_neg + 1, int(np.floor(eta * n / K))))
    nn = NearestNeighbors(n_neighbors=B + 1).fit(Xs)
    dists, idx = nn.kneighbors(Xs)
    dists, idx = dists[:, 1:], idx[:, 1:]
    sig = np.maximum(dists[:, k_pos - 1], 1e-8)
    r_p = np.repeat(np.arange(n), k_pos); c_p = idx[:, :k_pos].ravel(); d_p = dists[:, :k_pos].ravel()
    w_p = np.exp(-(d_p ** 2) / (2.0 * sig[r_p] * sig[c_p]))
    A_pos = csr_matrix((w_p, (r_p, c_p)), shape=(n, n)); A_pos_sym = 0.5 * (A_pos + A_pos.T)
    L_pos = snl(A_pos_sym)
    U0, gamma_k = embed_with_gap(L_pos, K)
    z_njw = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(U0)
    deg_p = np.asarray(A_pos_sym.sum(axis=1)).ravel()
    P = diags(np.where(deg_p > 0, 1.0 / np.maximum(deg_p, 1e-12), 0.0)) @ A_pos_sym
    P2 = (P @ P).tocsr(); P3 = (P2 @ P).tocsr(); P_multi = (0.5 * P2 + 0.5 * P3).tocsr()
    z_km = KMeans(n_clusters=K, n_init=5, random_state=0).fit_predict(Xs)
    z_gmm = GaussianMixture(n_components=K, covariance_type="diag", reg_covar=1e-4, random_state=0).fit_predict(Xs)
    z_ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xs)
    votes = np.column_stack([z_km, z_gmm, z_ward, z_njw])
    r_n, c_n, w_n = [], [], []
    norm_r = np.linspace(0.0, 1.0, max(1, B - k_pos))
    for i in range(n):
        cand = idx[i, k_pos:B]
        dis = (votes[cand] != votes[i]).mean(axis=1)
        gate = np.clip(0.5 * (1.0 + U0[cand] @ U0[i]), 0.1, 1.0)
        p_reach = np.asarray(P_multi[i, cand].todense()).ravel()
        score = dis * gate * (1.0 - 0.25 * norm_r[: len(cand)]) * np.exp(-p_reach / tau_path)
        top_idx = np.argsort(-score)[: min(k_neg, len(cand))]
        sel, sel_w = cand[top_idx], score[top_idx]
        keep = sel_w > 1e-4
        r_n.extend([i] * int(np.sum(keep))); c_n.extend(sel[keep].tolist()); w_n.extend(sel_w[keep].tolist())
    if len(w_n) == 0:
        return z_njw, z_njw, 0.0
    A_neg = csr_matrix((w_n, (r_n, c_n)), shape=(n, n)); A_neg_sym = 0.5 * (A_neg + A_neg.T)
    Q_neg = sns(A_neg_sym)
    q_norm = float(np.real(eigsh(Q_neg, k=1, which="LM", tol=1e-3, return_eigenvectors=False)[0]))
    r_dk = gamma_k / max(q_norm, 1e-6)
    if r_dk < r_min:
        return z_njw, z_njw, 0.0
    lam_star = float(min(0.10, c_beta * r_dk))
    U_star, _ = embed_with_gap(L_pos + lam_star * Q_neg, K)
    return z_njw, KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(U_star), lam_star


def v3_lambda(gap):
    r = gap / 2.0                      # r_DK = gamma_K / ||Q^-||_2, and ||Q^-||_2 = 2
    return 0.0 if r < 0.0025 else float(min(0.10, 4.0 * r))


def annulus_graphs(order, views, nj, n, K):
    hi = min(n - 1, max(KP + 1 + KN, int(np.floor(ETA * n / K))))
    L = hi - KP
    dec = 1 - 0.25 * np.arange(L) / max(1, L - 1)
    U0, z, m = nj["U0"], nj["z"], nj["m"]
    out = {"ORIG": ([], [], []), "V2": ([], [], []), "V3G-spec": ([], [], [])}
    B = max(16, min(int(2e7 // max(1, L * max(K, 1))), int(2e7 // n)))
    for a in range(0, n, B):
        b = min(n, a + B)
        C = order[a:b, KP:hi]
        rows = np.arange(a, b)
        V = np.zeros(C.shape, float)
        for v in views:
            V += (v[C] != v[rows, None])
        cij = V / 4.0
        g_o = np.clip(0.5 * (1 + np.einsum("bk,blk->bl", U0[rows], U0[C])), 0.1, 1.0)
        g_v = 1 - m[rows, None] * m[C] * (z[C] == z[rows, None])
        g3 = guard_vals(nj["P"], rows, C)
        for name, sc, floor in (("ORIG", cij * g_o * dec, True), ("V2", cij * g_v * dec, False),
                                ("V3G-spec", cij * g_o * dec * g3, True)):
            top = np.argsort(-sc, axis=1, kind="stable")[:, :KN]
            w = np.take_along_axis(sc, top, axis=1)
            if floor:
                w = np.maximum(w, 1e-4)
            out[name][0].append(np.repeat(rows, KN))
            out[name][1].append(np.take_along_axis(C, top, axis=1).ravel())
            out[name][2].append(w.ravel())
    return {k: tuple(np.concatenate(x) for x in v) for k, v in out.items()}, hi


def con_graph(order, views, n):
    rr, cc = [], []
    B = max(16, int(2e7 // n))
    for a in range(0, n, B):
        b = min(n, a + B)
        O = order[a:b]
        rows = np.arange(a, b)
        V = np.zeros(O.shape, np.int8)
        for v in views:
            V += (v[O] != v[rows, None]).astype(np.int8)
        top = np.argsort(-V, axis=1, kind="stable")[:, :KN]
        rr.append(np.repeat(rows, KN))
        cc.append(np.take_along_axis(O, top, axis=1).ravel())
    r, c = np.concatenate(rr), np.concatenate(cc)
    return r, c, np.ones(len(r))


def graph_stats(r, c, w, y, z, n):
    w = np.asarray(w, float)
    pos = w > 1e-12
    deg = np.bincount(r[pos], weights=w[pos], minlength=n) + np.bincount(c[pos], weights=w[pos], minlength=n)
    return dict(prec_w=float(np.sum(w * (y[r] != y[c])) / max(w.sum(), 1e-12)),
                prec_u=float(np.mean(y[r[pos]] != y[c[pos]])) if pos.any() else np.nan,
                njw_sep=float(np.mean(z[r[pos]] != z[c[pos]])) if pos.any() else np.nan,
                n_edges=int(pos.sum()), deg_gini=gini(deg))


def operator(Lp, N, lam, n):
    from scipy.sparse import eye
    return (Lp + lam * (eye(n, format="csr") + N)).tocsr()


# ----------------------------------------------------------------------------- tasks
def load_prep(d, with_x=False):
    meta = json.load(open(os.path.join(d, "meta.json")))
    if with_x:
        return np.load(os.path.join(d, "X.npy"))
    return (meta, np.load(os.path.join(d, "Xv.npy")), np.load(os.path.join(d, "y.npy")),
            np.load(os.path.join(d, "order.npy"), mmap_mode="r"), np.load(os.path.join(d, "ward.npy")))


def task_main(d, seed):
    from threadpoolctl import threadpool_limits
    from scipy.linalg import eigh
    from scipy.sparse import eye
    from sklearn.metrics import adjusted_rand_score as ARI
    from sklearn.metrics import normalized_mutual_info_score as NMI
    with threadpool_limits(1):
        meta, Xv, y, order, ward = load_prep(d)
        n, K, small = meta["n"], meta["K"], meta["n"] <= SMALL_N
        lams = LAMS_SMALL if small else LAMS_LARGE
        recs = []
        base = dict(dataset=meta["name"], group=meta["group"], n=n, K=K, seed=seed)
        t0 = time.time()
        nj = njw(order, n, K, seed)
        t_njw = time.time() - t0
        z0 = nj["z"]
        a0, n0 = ARI(y, z0), NMI(y, z0)

        def rec(method, embed, lam, z, extra=None, t=np.nan):
            r = dict(base, method=method, embed=embed, lam=lam, ari=ARI(y, z), nmi=NMI(y, z),
                     U=ARI(y, z) - a0, U_nmi=NMI(y, z) - n0, time_s=t, gap=nj["gap"],
                     mu_K=nj["mu_K"], mu_K1=nj["mu_K1"], median_margin=float(np.median(nj["m"])))
            if extra:
                r.update(extra)
            recs.append(r)
        rec("NJW", "-", 0.0, z0, t=t_njw)

        t0 = time.time()
        views = views_for(Xv, ward, z0, K, seed)
        t_views = time.time() - t0
        t0 = time.time()
        ann, hi = annulus_graphs(order, views, nj, n, K)
        t_ann = time.time() - t0
        graphs = {"ORIG": ann["ORIG"], "V2": ann["V2"], "V3G-spec": ann["V3G-spec"]}
        t0 = time.time()
        graphs["CON"] = con_graph(order, views, n)
        t_con = time.time() - t0
        graphs["FAR"] = (np.repeat(np.arange(n), KN), order[:, -KN:].ravel(), np.ones(n * KN))
        if small:
            graphs["BAND"] = (np.repeat(np.arange(n), KN), order[:, KP:KP + KN].ravel(), np.ones(n * KN))
        stats = {g: graph_stats(*graphs[g], y, z0, n) for g in graphs}
        Ns = {}
        for g, (r, c, w) in graphs.items():
            A = sym(r, c, w, n)
            Ns[g] = 2 * norm_reg(A, TAU) if g == "V2" else norm_own(A)
        tgraph = {"ORIG": t_ann, "V2": t_ann, "V3G-spec": t_ann, "CON": t_con, "FAR": 0.0, "BAND": 0.0}
        plan = []
        for g in Ns:
            for lam in lams:
                plan.append((g, "std", lam))
                if g in ("CON", "ORIG", "V2"):
                    plan.append((g, "TP", lam))
        if not small:
            plan = [p for p in plan if not (p[0] == "FAR" and p[2] != 0.1)]
        lam_star = float(np.clip(nj["gap"] / 2.0, 0.04, 0.10))
        plan.append(("ORIG", "std*", lam_star))
        lam_v3 = v3_lambda(nj["gap"])
        plan.append(("V3G-spec", "std*", lam_v3))
        for g, emb, lam in plan:
            t1 = time.time()
            M = operator(nj["Lp"], Ns[g], lam, n)
            if lam == 0.0:
                U, kept = None, 1.0
            elif emb == "TP":
                U = eig_tp(M, nj["t"], K, seed, n)
                kept = 1.0
            else:
                _, V = eig_std(M, K + 1, seed, n)
                U = V[:, :K]
                kept = float(np.linalg.norm(U.T @ nj["t"]))
            z = z0 if U is None else kmeans(U, K, seed)
            extra = dict(trivial_kept=kept, lam_star_unclipped=nj["gap"] / 2.0, annulus_hi=hi,
                         views_s=t_views, graph_s=tgraph.get(g, np.nan), **{f"g_{k}": v for k, v in stats[g].items()})
            rec(g, emb, lam, z, extra, t=time.time() - t1)
        if seed == 0 and n <= 12000:
            t1 = time.time()
            z_ls, z_g, lam_g = v3_release(load_prep(d, with_x=True), K)
            tt = time.time() - t1
            a_ls = ARI(y, z_ls)
            rec("NJW-localscale", "own", 0.0, z_ls, dict(U_vs_own_njw=0.0), t=tt)
            rec("V3G-release", "own", lam_g, z_g, dict(U_vs_own_njw=ARI(y, z_g) - a_ls, njw_localscale_ari=a_ls), t=tt)
        if small:  # SPONGE_sym on CON graph
            t1 = time.time()
            r, c, w = graphs["CON"]
            Ln = (eye(n, format="csr") - norm_own(sym(r, c, w, n))).toarray()
            ev, V = eigh(nj["Lp"].toarray() + 0.1 * np.eye(n), Ln + np.eye(n), subset_by_index=[0, K - 1])
            rec("SPONGE+CON", "gen", 0.1, kmeans(V, K, seed), t=time.time() - t1)
        if meta["group"] == "real_small":  # unknown-K
            kmax = min(15, n // 4)
            kreq = min(kmax + 1, n - 2)
            ev, _ = eig_std(nj["Lp"], kreq, seed, n)
            Kh = int(np.argmax(np.diff(ev)[1:kreq - 1]) + 2)
            nk = njw(order, n, Kh, seed)
            if Kh == K:
                ward_k = np.asarray(ward)
            else:
                from sklearn.cluster import AgglomerativeClustering
                ward_k = AgglomerativeClustering(n_clusters=Kh, linkage="ward").fit_predict(Xv)
            vk = views_for(Xv, ward_k, nk["z"], Kh, seed)
            annk, _ = annulus_graphs(order, vk, nk, n, Kh)
            ak, nmk = ARI(y, nk["z"]), NMI(y, nk["z"])
            outs = {"NJW": nk["z"]}
            Ao = norm_own(sym(*annk["ORIG"], n))
            outs["ORIG*"] = kmeans(eig_std(operator(nk["Lp"], Ao, float(np.clip(nk["gap"] / 2, .04, .1)), n), Kh + 1, seed, n)[1][:, :Kh], Kh, seed)
            Av = 2 * norm_reg(sym(*annk["V2"], n), TAU)
            for lam in (0.05, 0.1):
                outs[f"V2+TP@{lam}"] = kmeans(eig_tp(operator(nk["Lp"], Av, lam, n), nk["t"], Kh, seed, n), Kh, seed)
            Ac = norm_own(sym(*con_graph(order, vk, n), n))
            outs["CON@0.1"] = kmeans(eig_std(operator(nk["Lp"], Ac, 0.1, n), Kh + 1, seed, n)[1][:, :Kh], Kh, seed)
            for mname, z in outs.items():
                recs.append(dict(base, method=f"UK:{mname}", embed="-", lam=np.nan, ari=ARI(y, z), nmi=NMI(y, z),
                                 U=ARI(y, z) - ak, U_nmi=NMI(y, z) - nmk, K_hat=Kh))
        return recs


def task_fac(d, seed):
    """2x2 factorial: correct-edge geometry x error-edge geometry at controlled precision."""
    from threadpoolctl import threadpool_limits
    from sklearn.metrics import adjusted_rand_score as ARI
    with threadpool_limits(1):
        meta, Xv, y, order, ward = load_prep(d)
        order = np.asarray(order)
        n, K = meta["n"], meta["K"]
        nj = njw(order, n, K, seed)
        a0 = ARI(y, nj["z"])
        rng = np.random.RandomState(seed + 100)
        recs = []
        same = (y[order] == y[:, None])
        for pi in FAC_PIS:
            combos = [("Near", "Near"), ("Near", "Rand"), ("Rand", "Near"), ("Rand", "Rand")] if pi < 1 else [("Near", "-"), ("Rand", "-")]
            for gc, ge in combos:
                r, c = [], []
                nc_t = int(np.ceil(KN * pi))
                ne_t = KN - nc_t
                for i in range(n):
                    diff_pos = np.flatnonzero(~same[i])
                    same_pos = np.flatnonzero(same[i])
                    n_c, n_e = min(nc_t, len(diff_pos)), min(ne_t, len(same_pos))
                    if n_c + n_e < KN and len(diff_pos) > n_c:
                        n_c = min(len(diff_pos), KN - n_e)
                    pc = diff_pos[:n_c] if gc == "Near" else rng.choice(diff_pos, n_c, replace=False)
                    pe = same_pos[:n_e] if ge in ("Near", "-") else rng.choice(same_pos, n_e, replace=False)
                    sel = order[i, np.concatenate([pc, pe]).astype(int)]
                    r.append(np.full(len(sel), i))
                    c.append(sel)
                r, c = np.concatenate(r), np.concatenate(c)
                N = norm_own(sym(r, c, np.ones(len(r)), n))
                pa = float(np.mean(y[r] != y[c]))
                for lam in FAC_LAMS:
                    M = operator(nj["Lp"], N, lam, n)
                    _, V = eig_std(M, K + 1, seed, n)
                    U = V[:, :K]
                    kept = float(np.linalg.norm(U.T @ nj["t"]))
                    zs = kmeans(U, K, seed)
                    zt = kmeans(eig_tp(M, nj["t"], K, seed, n), K, seed)
                    recs.append(dict(dataset=meta["name"], group=meta["group"], n=n, K=K, seed=seed, pi_target=pi,
                                     pi_actual=pa, geo_correct=gc, geo_error=ge, lam=lam, gap=nj["gap"],
                                     mu_K1=nj["mu_K1"], trivial_kept=kept, ari0=a0,
                                     U_std=ARI(y, zs) - a0, U_TP=ARI(y, zt) - a0))
        return recs


def run_task(kind, d, seed):
    import pandas as pd
    t0 = time.time()
    recs = task_main(d, seed) if kind == "main" else task_fac(d, seed)
    out = os.path.join(PARTS, f"{kind}__{os.path.basename(d)}__s{seed}.csv")
    pd.DataFrame(recs).to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    return time.time() - t0


# ----------------------------------------------------------------------------- GPU feature extraction
def gpu_busy():
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return max(int(x) for x in q.stdout.split()) > 20
    except Exception:
        return False


def download(url, dst, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            os.replace(dst + ".part", dst)
            return True
        except Exception as e:
            say(f"    download failed (attempt {k + 1}): {e!r}")
            time.sleep(5)
    return False


def extract_features():
    out_dir = os.path.join(DATA, "features")
    os.makedirs(out_dir, exist_ok=True)
    todo = [n for n in ("imagenette", "flowers") if not os.path.exists(os.path.join(out_dir, n + ".npz"))]
    if not todo:
        say("  feature file exists, skipping")
        return
    try:
        import torch
        import torchvision
        from torchvision import transforms
    except Exception as e:
        say(f"  torch/torchvision unavailable; image datasets skipped: {e!r}")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say(f"  using {'GPU' if dev == 'cuda' else 'CPU (no GPU detected; slower)'}")
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    raw = os.path.join(DATA, "raw")
    os.makedirs(raw, exist_ok=True)
    sets = {}
    if "imagenette" in todo:
        tgz = os.path.join(raw, "imagenette2-320.tgz")
        root = os.path.join(raw, "imagenette2-320", "val")
        if not os.path.isdir(root):
            if os.path.exists(tgz) or download("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz", tgz):
                with tarfile.open(tgz) as tf_:
                    mem = [m for m in tf_.getmembers() if m.name.startswith("imagenette2-320/val/")
                           and not m.name.startswith("/") and ".." not in m.name and (m.isfile() or m.isdir())]
                    tf_.extractall(raw, members=mem)
        if os.path.isdir(root):
            sets["imagenette"] = torchvision.datasets.ImageFolder(root, transform=tf)
    if "flowers" in todo:
        try:
            parts = [torchvision.datasets.Flowers102(raw, split=s, transform=tf, download=True) for s in ("train", "val", "test")]
            sets["flowers"] = torch.utils.data.ConcatDataset(parts)
        except Exception as e:
            say(f"  Flowers102 download failed, skipped: {e!r}")
    if not sets:
        return
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    for name, dset in sets.items():
        dl = torch.utils.data.DataLoader(dset, batch_size=64, shuffle=False, num_workers=4)
        feats, labs = [], []
        busy, t_start = False, time.time()
        nb = len(dl)
        for bi, (xb, yb) in enumerate(dl, 1):
            if dev == "cuda" and (bi == 1 or bi % 20 == 0):
                time.sleep(1.0)
                busy = gpu_busy()
            t1 = time.time()
            with torch.no_grad():
                feats.append(model(xb.to(dev)).float().cpu().numpy())
            labs.append(np.asarray(yb))
            if busy:
                time.sleep(2 * (time.time() - t1))
            if bi % 10 == 0 or bi == nb:
                el = time.time() - t_start
                state = "paused (machine busy)" if busy else "running (machine idle)"
                say(f"  {name} [{bi}/{nb}] {state} | ETA {el / bi * (nb - bi) / 60:.1f} min")
        np.savez(os.path.join(out_dir, name + ".npz"), X=np.concatenate(feats), y=np.concatenate(labs))
        say(f"  {name} features done: {sum(len(f) for f in feats)} images")


# ----------------------------------------------------------------------------- MNIST-70k
def run_mnist70k():
    import pandas as pd
    from scipy.sparse import eye
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score as ARI
    from sklearn.metrics import normalized_mutual_info_score as NMI
    from sklearn.metrics import pairwise_distances
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    out = os.path.join(PARTS, "mnist70k.csv")
    if os.path.exists(out):
        say("  already done, skipping")
        return
    from sklearn.datasets import fetch_openml
    say("  [1/6] downloading MNIST")
    ds = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", data_home=os.path.join(DATA, "openml"))
    y = ds.target.astype(int)
    X = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(ds.data.astype(np.float32))).astype(float)
    n, K, seed = len(y), 10, 0
    recs, T = [], {}
    say("  [2/6] building the kNN graph")
    t0 = time.time()
    B = 512
    knn = np.empty((n, KP), np.int32)
    for a in range(0, n, B):
        b = min(n, a + B)
        D = pairwise_distances(X[a:b], X)
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        p = np.argpartition(D, KP, axis=1)[:, :KP]
        o = np.argsort(np.take_along_axis(D, p, 1), axis=1, kind="stable")
        knn[a:b] = np.take_along_axis(p, o, 1)
    order_knn = knn
    say("  [3/6] NJW")
    nj = njw(order_knn, n, K, seed)
    T["njw"] = time.time() - t0
    a0, n0 = ARI(y, nj["z"]), NMI(y, nj["z"])
    say("  [4/6] voting clusterings")
    t1 = time.time()
    Ap = sym(np.repeat(np.arange(n), KP), knn.ravel(), np.ones(n * KP), n)
    ward = AgglomerativeClustering(n_clusters=K, linkage="ward", connectivity=Ap).fit_predict(X)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(X)
    gm = GaussianMixture(n_components=K, covariance_type="diag", random_state=seed).fit_predict(X)
    views = (km, gm, ward, nj["z"])
    say("  [5/6] ring negative edges")
    hi = min(n - 1, max(KP + 1 + KN, int(np.floor(ETA * n / K))))
    L = hi - KP
    dec = 1 - 0.25 * np.arange(L) / max(1, L - 1)
    acc = {"ORIG": ([], [], []), "V2": ([], [], []), "V3G-spec": ([], [], [])}
    U0, z, m = nj["U0"], nj["z"], nj["m"]
    B2 = 256
    for a in range(0, n, B2):
        b = min(n, a + B2)
        D = pairwise_distances(X[a:b], X)
        D[np.arange(b - a), np.arange(a, b)] = np.inf
        p = np.argpartition(D, hi, axis=1)[:, :hi]
        o = np.argsort(np.take_along_axis(D, p, 1), axis=1, kind="stable")
        C = np.take_along_axis(p, o, 1)[:, KP:hi]
        rows = np.arange(a, b)
        V = np.zeros(C.shape, float)
        for v in views:
            V += (v[C] != v[rows, None])
        cij = V / 4
        g_o = np.clip(0.5 * (1 + np.einsum("bk,blk->bl", U0[rows], U0[C])), 0.1, 1.0)
        g_v = 1 - m[rows, None] * m[C] * (z[C] == z[rows, None])
        g3 = guard_vals(nj["P"], rows, C)
        for name, sc, fl in (("ORIG", cij * g_o * dec, True), ("V2", cij * g_v * dec, False),
                             ("V3G-spec", cij * g_o * dec * g3, True)):
            top = np.argsort(-sc, axis=1, kind="stable")[:, :KN]
            w = np.take_along_axis(sc, top, 1)
            acc[name][0].append(np.repeat(rows, KN))
            acc[name][1].append(np.take_along_axis(C, top, 1).ravel())
            acc[name][2].append((np.maximum(w, 1e-4) if fl else w).ravel())
        if (a // B2) % 40 == 0:
            say(f"    [{b}/{n}]")
    T["views_graph"] = time.time() - t1
    gr = {k: tuple(np.concatenate(x) for x in v) for k, v in acc.items()}
    say("  [6/6] clustering")
    jobs = [("ORIG", "std*", float(np.clip(nj["gap"] / 2, .04, .1))), ("V3G-spec", "std*", v3_lambda(nj["gap"])),
            ("V2", "TP", 0.05), ("V2", "TP", 0.1), ("V2", "std", 0.05)]
    for g, emb, lam in jobs:
        t2 = time.time()
        if lam == 0.0:
            recs.append(dict(dataset="MNIST-70k", method=g, embed=emb, lam=0.0, ari=a0, nmi=n0, U=0.0, U_nmi=0.0))
            say(f"    {g} {emb} lambda=0 (falls back to NJW)")
            continue
        N = 2 * norm_reg(sym(*gr[g], n), TAU) if g == "V2" else norm_own(sym(*gr[g], n))
        M = operator(nj["Lp"], N, lam, n)
        if emb == "TP":
            U = eig_tp(M, nj["t"], K, seed, n)
        else:
            U = eig_std(M, K + 1, seed, n)[1][:, :K]
        zz = kmeans(U, K, seed)
        st = graph_stats(*gr[g], y, nj["z"], n)
        recs.append(dict(dataset="MNIST-70k", method=g, embed=emb, lam=lam, ari=ARI(y, zz), nmi=NMI(y, zz),
                         U=ARI(y, zz) - a0, U_nmi=NMI(y, zz) - n0, time_embed_s=time.time() - t2,
                         time_njw_s=T["njw"], time_views_graph_s=T["views_graph"],
                         peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                         **{f"g_{k}": v for k, v in st.items()}))
        say(f"    {g} {emb} λ={lam:.3f} ARI={recs[-1]['ari']:.4f} (NJW {a0:.4f})")
    recs.append(dict(dataset="MNIST-70k", method="NJW", embed="-", lam=0.0, ari=a0, nmi=n0, U=0.0, U_nmi=0.0,
                     time_njw_s=T["njw"]))
    pd.DataFrame(recs).to_csv(out, index=False)


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dev", "heldout"], required=True)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--time-budget-min", type=float, default=0.0, help="stop submitting new tasks after this (0 = no limit)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    import pandas as pd
    os.makedirs(PARTS, exist_ok=True)
    t_all = time.time()
    say(f"{VERSION}  part={args.part}")
    ncpu = os.cpu_count() or 2
    W = args.workers or max(1, min(16, ncpu // 2))
    say(f"CPU cores {ncpu}, {W} jobs in parallel")
    stages = 5 if args.part == "heldout" else 3
    st = 1
    if args.part == "heldout":
        say(f"\n=== stage {st}/{stages}: image features (GPU)===")
        extract_features()
        st += 1
    say(f"\n=== stage {st}/{stages}: download and preprocessing ===")
    if args.part == "dev":
        dsets, failed = dev_datasets(), []
    else:
        dsets, failed = heldout_datasets()
    dirs = []
    for i, ds in enumerate(dsets, 1):
        say(f"  [{i}/{len(dsets)}] {ds['name']} (n={len(ds['y'])}, K={ds['K']})")
        try:
            dirs.append(prepare(ds))
        except Exception as e:
            failed.append((ds["name"], repr(e)))
            say(f"    preprocessing failed, skipped: {e!r}")
    st += 1

    say(f"\n=== stage {st}/{stages}: main and factor experiments ===")
    tasks = []
    for d in dirs:
        meta = json.load(open(os.path.join(d, "meta.json")))
        n, K = meta["n"], meta["K"]
        small = n <= SMALL_N
        seeds = range(1 if args.quick else (10 if small else 3))
        cost = (n ** 1.6) * (1 + K / 10)
        for s in seeds:
            tasks.append(("main", d, s, cost * (6 if small else 2)))
        if meta["group"] in ("real_small", "synth", "stress"):
            for s in range(1 if args.quick else 3):
                tasks.append(("fac", d, s, cost * 4))
    tasks.sort(key=lambda x: -x[3])
    done_names = set(os.listdir(PARTS))
    todo = [t for t in tasks if f"{t[0]}__{os.path.basename(t[1])}__s{t[2]}.csv" not in done_names]
    total, ndone = len(tasks), len(tasks) - len(todo)
    cost_all = sum(t[3] for t in todo)
    say(f"  {total} jobs, {ndone} done, {len(todo)} to run now")
    errors = []
    t_stage, cost_done = time.time(), 0.0
    stopped = False
    with ProcessPoolExecutor(max_workers=W) as ex:
        futs = {}
        it = iter(todo)
        for _ in range(W * 2):
            t = next(it, None)
            if t is None:
                break
            futs[ex.submit(run_task, t[0], t[1], t[2])] = t
        while futs:
            for f in as_completed(list(futs)):
                t = futs.pop(f)
                try:
                    f.result()
                except Exception:
                    errors.append((t[0], os.path.basename(t[1]), t[2], traceback.format_exc()))
                    with open(os.path.join(PARTS, f"ERR__{t[0]}__{os.path.basename(t[1])}__s{t[2]}.txt"), "w") as fh:
                        fh.write(traceback.format_exc())
                ndone += 1
                cost_done += t[3]
                el = time.time() - t_stage
                eta = el / max(cost_done, 1e-9) * (cost_all - cost_done) / 60
                say(f"  [{ndone}/{total}] {json.load(open(os.path.join(t[1], 'meta.json')))['name']} {t[0]} seed {t[2]} done | ETA {eta:.1f} min")
                over = args.time_budget_min and (time.time() - t_all) / 60 > args.time_budget_min
                nt = None if over else next(it, None)
                if over:
                    stopped = True
                if nt is not None:
                    futs[ex.submit(run_task, nt[0], nt[1], nt[2])] = nt
                break
    st += 1
    if stopped:
        say("\ntime limit reached; stopping here (re-running the same command resumes)")
        sys.exit(3)

    if args.part == "heldout":
        say(f"\n=== stage {st}/{stages}: MNIST-70k ===")
        try:
            run_mnist70k()
        except Exception as e:
            failed.append(("MNIST-70k", repr(e)))
            say(f"  MNIST-70k failed, skipped: {e!r}")
        st += 1

    say(f"\n=== stage {st}/{stages}: aggregating results ===")
    for kind in ("main", "fac"):
        fs = [os.path.join(PARTS, f) for f in os.listdir(PARTS) if f.startswith(kind + "__") and f.endswith(".csv")]
        if fs:
            pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).to_csv(os.path.join(RES, f"{kind}_{args.part}.csv"), index=False)
    if os.path.exists(os.path.join(PARTS, "mnist70k.csv")):
        shutil.copy(os.path.join(PARTS, "mnist70k.csv"), os.path.join(RES, "mnist70k.csv"))
    pd.DataFrame(failed, columns=["dataset", "error"]).to_csv(os.path.join(RES, f"failed_{args.part}.csv"), index=False)
    env = dict(version=VERSION, python=sys.version, cpu=ncpu, workers=W, minutes=(time.time() - t_all) / 60)
    for mod in ("numpy", "scipy", "sklearn", "pandas", "torch", "torchvision"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    json.dump(env, open(os.path.join(RES, f"env_{args.part}.json"), "w"), indent=1)

    mp = os.path.join(RES, f"main_{args.part}.csv")
    if os.path.exists(mp):
        df = pd.read_csv(mp)
        df["key"] = df.method + "|" + df.embed.astype(str) + "|" + df.lam.round(3).astype(str)
        show = {"V2|TP|0.05": "v2 λ=0.05", "V2|TP|0.1": "v2 λ=0.10", "CON|std|0.1": "CON λ=0.10"}
        say("\n  mean ARI change per group (relative to NJW) / worst dataset:")
        for g in sorted(df.group.unique()):
            sub = df[df.group == g]
            line = [f"{g:11s}"]
            per = sub[(sub.method == "ORIG") & (sub.embed == "std*")].groupby("dataset").U.mean()
            line.append(f"original {per.mean():+.3f}/{per.min():+.3f}" if len(per) else "")
            per = sub[(sub.method == "V3G-spec") & (sub.embed == "std*")].groupby("dataset").U.mean()
            line.append(f"v3 same-graph {per.mean():+.3f}/{per.min():+.3f}" if len(per) else "")
            per = sub[sub.method == "V3G-release"].groupby("dataset").U.mean()
            line.append(f"v3 original {per.mean():+.3f}/{per.min():+.3f}" if len(per) else "")
            for k, lab in show.items():
                per = sub[sub.key == k].groupby("dataset").U.mean()
                if len(per):
                    line.append(f"{lab} {per.mean():+.3f}/{per.min():+.3f}")
            say("   " + " | ".join(x for x in line if x))
    stamp = time.strftime("%Y%m%d_%H%M")
    zp = os.path.join(HERE, f"results_{args.part}_{stamp}.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in os.listdir(RES):
            p = os.path.join(RES, f)
            if os.path.isfile(p):
                zf.write(p, f)
    say(f"\ndone in {(time.time() - t_all) / 60:.1f} min; {len(errors)} failed jobs, {len(failed)} failed datasets")
    say(f"result file: {zp}")
    say("done")


if __name__ == "__main__":
    main()
