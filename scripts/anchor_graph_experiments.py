#!/usr/bin/env python3
"""
Anchor-graph rerun v3.1 (MNIST-70k, Fashion-MNIST-70k, Covertype-100k, CIFAR-10-60k), CPU only.

v3.1 adds the loaders for Fashion-MNIST-70k and CIFAR-10-60k; every computation is the same as v3,
so part files keep the v3 tag. Datasets fixed before any run of the two new sets (2026-12-14).

Same experiment as v2 (seeds 0-4, lam in {0.05, 0.10}, pi in {0.70, 0.90}, k_neg = 20,
anchor graph m = 800, k_a = 5; Near-a / Near-b / Rand error geometries; Naive M_A,
PathGuard, SepGate, P2Sep-Anchor, SPONGE_sym, Flexible CSP; Covertype stratified 100k).

Changes from v2:
 1. Stall check: exit when one step makes no progress for 30 minutes (v2 exited after
    30 minutes of total run time).
 2. Constraint sampling vectorised (uniform, without replacement, self excluded; rows with a
    repeat are redrawn). v2 drew per node with rng.choice, about 100 s per build at 100k.
 3. Progress n/N for every step, class-in-session state, estimated minutes left.
 4. Part files are named with every setting (lam, pi, k_neg, tol, maxiter, version).
 5. Data stay in ./data (OpenML cache and the prepared arrays, made once, not per seed).
 6. Anchor-NJW uses unit eigenvectors (standard NJW) and a lam = 0 check confirms that the
    M_A solver gives the same subspace.
 7. Complete records: labels of every method, eigenvalues, explicit residuals, eigen gap,
    weighted precision of the constraint edges after each filter.
 8. When a class is in session (GPU use > 20 %) the CPU thread count is halved; nice 10.
 9. PCP row says "not run (dense reference implementation)", not "infeasible".
10. SPONGE / Flexible CSP: when LOBPCG stops early without reaching tol, it is restarted from
    its own last iterate, at most twice; the count is recorded.
"""

import argparse
import glob
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time
import traceback
import warnings
import zipfile

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, lobpcg
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import normalized_mutual_info_score as NMI
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

VERSION = "anchor_rerun_server v3.1 (2026-12-14)"
CALC_TAG = "v3"   # computations unchanged since v3
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results_v3")
PARTS = os.path.join(OUT, "parts")
LABELS = os.path.join(OUT, "labels")
STALL_S = int(os.environ.get("ANCHOR_STALL_S", 30 * 60))
K_NEG = 20
M_ANC, K_ANC = 800, 5
DATASETS = {"mnist70k": ("MNIST-70k", 10), "fashion70k": ("Fashion-MNIST-70k", 10),
            "covertype100k": ("Covertype-100k", 7), "cifar10_60k": ("CIFAR-10-60k", 10)}
OPENML_ID = {"mnist70k": 554, "fashion70k": 40996, "covertype100k": 1596}
CIFAR_FEAT = os.path.join(DATA, "features", "cifar10_resnet50_pca50.npz")
# (method, error geometry, PathGuard, SepGate)
MA_METHODS = [
    ("Naive_MA_Near_a", "near_a", False, False),
    ("Naive_MA_Near_b", "near_b", False, False),
    ("Naive_MA_Rand", "rand", False, False),
    ("PathGuard-only", "rand", True, False),
    ("SepGate-only", "rand", False, True),
    ("P2Sep-Anchor", "rand", True, True),
]


def say(msg):
    print(msg, flush=True)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


# ----------------------------------------------------------------------------- run control
class Watchdog:
    """Exit when no step has started or finished for STALL_S seconds."""

    def __init__(self, limit_s):
        self.limit = limit_s
        self.t = time.time()
        self.what = "start"

    def beat(self, what):
        self.t = time.time()
        self.what = what

    def start(self):
        def loop():
            while True:
                time.sleep(min(30, max(1, self.limit // 4)))
                if time.time() - self.t > self.limit:
                    say(f"no progress for {self.limit // 60} min (stuck at: {self.what}); exiting")
                    say("finished work is saved; re-running the same command resumes from the checkpoint")
                    os._exit(2)

        threading.Thread(target=loop, daemon=True).start()


def gpu_busy():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return max(int(x) for x in q.stdout.split()) > 20
    except Exception:
        return False


class Throttle:
    """Full thread budget when no class is in session, half of it when one is."""

    def __init__(self, base):
        self.base = base
        self.busy = False
        self.t_check = 0.0

    def threads(self):
        if time.time() - self.t_check > 60:
            self.busy = gpu_busy()
            self.t_check = time.time()
        return max(1, self.base // 2) if self.busy else self.base

    def state(self):
        return "paused (machine busy)" if self.busy else "running (machine idle)"


class Progress:
    def __init__(self, plan, thr):
        self.plan = list(plan)          # remaining (ds_key, kind)
        self.total = len(plan)
        self.done = 0
        self.hist = {}
        self.thr = thr

    def _est(self, ds, kind):
        h = self.hist.get((ds, kind))
        if h:
            return float(np.mean(h))
        other = [float(np.mean(v)) for (d, k), v in self.hist.items() if k == kind]
        if other:
            return float(np.mean(other))
        allv = [x for v in self.hist.values() for x in v]
        return float(np.mean(allv)) if allv else 0.0

    def skip(self, ds, kinds):
        for k in kinds:
            self.plan.remove((ds, k))
            self.done += 1

    def step(self, ds, kind, dt, msg):
        self.hist.setdefault((ds, kind), []).append(dt)
        self.plan.remove((ds, kind))
        self.done += 1
        left = sum(self._est(d, k) for d, k in self.plan) / 60.0
        say(f"[{self.done}/{self.total}] {msg}  {dt:.0f} s  {self.thr.state()}  ETA {left:.0f} min")


def job_kinds(n_pi, n_lam):
    kinds = ["load", "anchor", "njw", "check0", "near_a", "near_b"]
    for _ in range(n_pi):
        kinds += ["cons", "filter"] + ["solve"] * (len(MA_METHODS) * n_lam) + ["sponge", "fcsp"]
    return kinds


# ----------------------------------------------------------------------------- data
def load_raw(ds_key):
    from sklearn.datasets import fetch_openml
    did = OPENML_ID[ds_key]
    try:
        b = fetch_openml(data_id=did, as_frame=False, parser="liac-arff",
                         data_home=os.path.join(DATA, "openml"))
    except Exception as e:
        say(f"  download failed ({e!r}); using the local cache")
        b = fetch_openml(data_id=did, as_frame=False, parser="liac-arff", download_if_missing=False)
    return b.data, b.target


def load_prepared(ds_key):
    path = os.path.join(DATA, "prep", f"{ds_key}_prep_v3.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X"], d["y"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if ds_key == "cifar10_60k":
        # ResNet-50 (ImageNet) pooled features, standardised and reduced to 50 by PCA on the GPU server
        d = np.load(CIFAR_FEAT)
        X, y, idx = d["X"], d["y"].astype(int), np.arange(len(d["y"]))
        X = np.ascontiguousarray(X, dtype=np.float64)
        np.savez(path + ".tmp.npz", X=X, y=y, idx=idx)
        os.replace(path + ".tmp.npz", path)
        return X, y
    Xr, yr = load_raw(ds_key)
    if ds_key in ("mnist70k", "fashion70k"):
        X = PCA(n_components=50, random_state=0).fit_transform(StandardScaler().fit_transform(Xr.astype(np.float32)))
        y = np.asarray(yr).astype(int)
        idx = np.arange(len(y))
    else:
        Xs = StandardScaler().fit_transform(Xr.astype(np.float32))
        _, yy = np.unique(yr, return_inverse=True)
        idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=100000, random_state=0).split(Xs, yy))
        X, y = Xs[idx], yy[idx]
    X = np.ascontiguousarray(X, dtype=np.float64)
    np.savez(path + ".tmp.npz", X=X, y=y, idx=idx)
    os.replace(path + ".tmp.npz", path)
    return X, y


# ----------------------------------------------------------------------------- graph and baselines
def build_anchor_graph(X, seed, n_jobs):
    n = X.shape[0]
    mbk = MiniBatchKMeans(n_clusters=M_ANC, batch_size=min(4096, n), n_init=3, max_iter=30, random_state=seed)
    mbk.fit(X)
    nn = NearestNeighbors(n_neighbors=K_ANC, n_jobs=n_jobs).fit(mbk.cluster_centers_)
    dists, aidx = nn.kneighbors(X)
    sigma = max(float(np.median(dists[:, -1])), 1e-6)
    w = np.exp(-(dists ** 2) / (2.0 * sigma * sigma))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    d_anc = np.maximum(np.bincount(aidx.ravel(), weights=w.ravel(), minlength=M_ANC), 1e-12)
    aval = w / np.sqrt(d_anc[aidx])
    Zh = sp.csr_matrix((aval.ravel(), (np.repeat(np.arange(n), K_ANC), aidx.ravel())), shape=(n, M_ANC))
    return Zh, aidx.astype(np.int32), aval, sigma


def solve_anchor_njw(Zh, K, seed):
    t0 = time.time()
    G = (Zh.T @ Zh).toarray()
    w, W = np.linalg.eigh(G)
    w, W = w[::-1], W[:, ::-1]
    V = Zh @ W[:, :K]
    V /= np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-12)   # unit eigenvectors of Zh Zh^T
    evals_M = 1.0 - w[:K]
    R = V - Zh @ (Zh.T @ V) - V * evals_M
    res = float(np.max(np.linalg.norm(R, axis=0)))
    gap = float(w[K - 1] - w[K])
    U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    t_eig = time.time() - t0
    t1 = time.time()
    z = MiniBatchKMeans(n_clusters=K, batch_size=min(4096, U.shape[0]), n_init=10, random_state=seed).fit_predict(U)
    return dict(U=U, V=V, evals=evals_M, gap=gap, z=z, t_solve=t_eig, t_km=time.time() - t1, res=res)


def precompute_near(Xf, y, max_err, batch=1024):
    """For each point, its max_err nearest same-class points in Xf (exact, self excluded)."""
    n = len(y)
    out = np.empty((n, max_err), dtype=np.int64)
    X64 = np.ascontiguousarray(Xf, dtype=np.float64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        Xc = X64[ic]
        nc = len(ic)
        k = min(max_err, nc - 1)
        sq = np.einsum("ij,ij->i", Xc, Xc)
        oc = np.empty((nc, max_err), dtype=np.int64)
        for s in range(0, nc, batch):
            e = min(s + batch, nc)
            D = sq[s:e, None] + sq[None, :] - 2.0 * (Xc[s:e] @ Xc.T)
            D[np.arange(e - s), np.arange(s, e)] = np.inf
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
            o = np.argsort(np.take_along_axis(D, part, axis=1), axis=1, kind="stable")
            ch = np.take_along_axis(part, o, axis=1)
            if k < max_err:
                ch = np.hstack([ch, np.repeat(ch[:, -1:], max_err - k, axis=1)])
            oc[s:e] = ch
        out[ic] = ic[oc]
    return out


def draw_distinct(rng, high, nrow, k):
    """nrow rows of k distinct integers from [0, high), uniform; rows with a repeat are redrawn."""
    out = rng.randint(0, high, size=(nrow, k))
    if k <= 1:
        return out
    while True:
        s = np.sort(out, axis=1)
        bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
        if bad.size == 0:
            return out
        out[bad] = rng.randint(0, high, size=(bad.size, k))


def build_constraints(y, pi, geom, near_idx, seed):
    """k_neg directed cannot-links per node: round(k_neg*pi) to other classes, the rest to the own class."""
    t0 = time.time()
    n = len(y)
    rng = np.random.RandomState(seed)
    n_corr = int(round(K_NEG * pi))
    n_err = K_NEG - n_corr
    cols = np.empty((n, K_NEG), dtype=np.int64)
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        pool = np.flatnonzero(y != c)
        nc = len(ic)
        if len(pool) >= n_corr:
            pos = draw_distinct(rng, len(pool), nc, n_corr)
        else:
            pos = rng.randint(0, len(pool), size=(nc, n_corr))
        cd = pool[pos]
        if n_err > 0:
            if geom in ("near_a", "near_b"):
                ed = near_idx[ic, :n_err]
            else:
                if nc - 1 >= n_err:
                    p = draw_distinct(rng, nc - 1, nc, n_err)
                else:
                    p = rng.randint(0, nc - 1, size=(nc, n_err))
                p = p + (p >= np.arange(nc)[:, None])
                ed = ic[p]
            cols[ic] = np.hstack([cd, ed])
        else:
            cols[ic] = cd
    rows = np.repeat(np.arange(n), K_NEG)
    cc = cols.ravel()
    if np.any(rows == cc):
        raise RuntimeError("constraint to itself")
    corr = int(np.sum(y[rows] != y[cc]))
    err = int(np.sum(y[rows] == y[cc]))
    S_dir = sp.csr_matrix((np.ones(n * K_NEG), (rows, cc)), shape=(n, n))
    S = (0.5 * (S_dir + S_dir.T)).tocsr()
    return S, corr, err, corr / float(corr + err), time.time() - t0


def filter_anchor(S, aidx, aval, U0, y, use_path, use_sep, chunk=500000):
    t0 = time.time()
    St = sp.triu(S, k=1).tocoo()
    ii, jj = St.row.astype(np.int64), St.col.astype(np.int64)
    w = St.data.astype(np.float64).copy()
    if use_path and len(ii):
        p = np.zeros(len(ii))
        for s in range(0, len(ii), chunk):
            e = min(s + chunk, len(ii))
            ai, aj = aidx[ii[s:e]], aidx[jj[s:e]]
            vi, vj = aval[ii[s:e]], aval[jj[s:e]]
            acc = np.zeros(e - s)
            for a in range(K_ANC):
                for b in range(K_ANC):
                    acc += (ai[:, a] == aj[:, b]) * vi[:, a] * vj[:, b]
            p[s:e] = acc
        w *= np.exp(-20.0 * p)
    if use_sep and len(ii):
        sep = np.empty(len(ii))
        for s in range(0, len(ii), chunk):
            e = min(s + chunk, len(ii))
            cos = np.einsum("ij,ij->i", U0[ii[s:e]], U0[jj[s:e]])
            sep[s:e] = np.clip(0.5 * (1.0 - cos), 0.0, 1.0)
        w *= sep ** 2
    corr = y[ii] != y[jj]
    w_corr, w_err = float(w[corr].sum()), float(w[~corr].sum())
    n = S.shape[0]
    Su = sp.csr_matrix((w, (ii, jj)), shape=(n, n))
    Sf = (Su + Su.T).tocsr()
    Q = (sp.diags(np.asarray(Sf.sum(axis=1)).ravel()) + Sf).tocsr()
    stats = dict(n_edges=int(len(ii)), w_corr=w_corr, w_err=w_err,
                 w_prec=w_corr / (w_corr + w_err) if w_corr + w_err > 0 else np.nan,
                 q_nnz=int(Q.nnz))
    return Q, time.time() - t0, stats


# ----------------------------------------------------------------------------- solvers
def _kmeans(V, K, seed):
    U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    t1 = time.time()
    z = MiniBatchKMeans(n_clusters=K, batch_size=min(4096, U.shape[0]), n_init=10, random_state=seed).fit_predict(U)
    return z, time.time() - t1


def solve_ma(Zh, Q, K, lam, seed, tol, maxiter):
    """K smallest eigenpairs of M_A = I - Zh Zh^T + lam*Q (ARPACK, which='SA')."""
    n = Zh.shape[0]
    ZT = Zh.T.tocsr()
    cnt = [0]

    def apply(V):
        out = V - Zh @ (ZT @ V)
        if lam:
            out = out + lam * (Q @ V)
        return out

    def mv(v):
        cnt[0] += 1
        return apply(v)

    op = LinearOperator((n, n), matvec=mv, dtype=np.float64)
    v0 = np.random.RandomState(seed).randn(n)
    t0 = time.time()
    conv = True
    try:
        ev, V = eigsh(op, k=K, which="SA", v0=v0, tol=tol, maxiter=maxiter)
    except ArpackNoConvergence as e:
        conv, ev, V = False, e.eigenvalues, e.eigenvectors
    t_solve = time.time() - t0
    if V.shape[1] == 0:
        return dict(z=None, V=None, evals=np.array([]), t_solve=t_solve, t_km=0.0, res=np.nan,
                    mv=cnt[0], conv=False, n_conv=0)
    o = np.argsort(ev)
    ev, V = ev[o], V[:, o]
    res = float(np.max(np.linalg.norm(apply(V) - V * ev, axis=0)))
    z, t_km = _kmeans(V, K, seed)
    return dict(z=z, V=V, evals=ev, t_solve=t_solve, t_km=t_km, res=res, mv=cnt[0], conv=conv, n_conv=V.shape[1])


def _lobpcg(A_apply, B_apply, n, K, seed, tol, maxiter):
    A_op = LinearOperator((n, n), matvec=A_apply, matmat=A_apply, dtype=np.float64)
    B_op = LinearOperator((n, n), matvec=B_apply, matmat=B_apply, dtype=np.float64)
    X0 = np.random.RandomState(seed).randn(n, K)
    t0 = time.time()
    iters, restarts = 0, 0
    while True:
        # LOBPCG can stop early when its Rayleigh-Ritz step becomes ill-conditioned;
        # restarting from its own last iterate (at most twice) usually finishes the job.
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            ev, V, hist = lobpcg(A_op, X0, B=B_op, largest=False, tol=tol, maxiter=maxiter,
                                 retResidualNormsHistory=True)
        iters += len(hist)
        conv = not any("not reaching the requested tolerance" in str(w.message) for w in wl)
        if conv or restarts >= 2:
            break
        restarts += 1
        X0 = V
    t_solve = time.time() - t0
    o = np.argsort(ev)
    ev, V = ev[o], V[:, o]
    R = A_apply(V) - B_apply(V) * ev
    res = float(np.max(np.linalg.norm(R, axis=0) / np.maximum(np.linalg.norm(V, axis=0), 1e-300)))
    z, t_km = _kmeans(V, K, seed)
    return dict(z=z, evals=ev, t_solve=t_solve, t_km=t_km, res=res, mv=iters, conv=conv, n_conv=V.shape[1],
                res_lobpcg=float(np.max(hist[-1])) if len(hist) else np.nan, restarts=restarts)


def solve_sponge_sym(Zh, S, K, seed, tol, maxiter, tau_pos=1.0, tau_neg=0.1):
    """SPONGE_sym: (L_pos + tau_neg I) v = theta (L_neg_sym + tau_pos I) v."""
    n = Zh.shape[0]
    ZT = Zh.T.tocsr()
    ds = np.maximum(np.asarray(S.sum(axis=1)).ravel(), 1e-12)
    Dm = sp.diags(1.0 / np.sqrt(ds))
    Sn = (Dm @ S @ Dm).tocsr()

    def A(V):
        return (1.0 + tau_neg) * V - Zh @ (ZT @ V)

    def B(V):
        return (1.0 + tau_pos) * V - Sn @ V

    return _lobpcg(A, B, n, K, seed, tol, maxiter)


def solve_flex_csp(Zh, S, K, seed, tol, maxiter, tau=1.1):
    """Flexible CSP (cannot-links only): L_pos v = theta (-S + beta I) v, beta = 1.1 ||S||."""
    n = Zh.shape[0]
    ZT = Zh.T.tocsr()
    q = float(abs(eigsh(S, k=1, which="LM", tol=1e-3, return_eigenvectors=False)[0]))
    beta = tau * max(q, 1e-8)

    def A(V):
        return V - Zh @ (ZT @ V)

    def B(V):
        return beta * V - S @ V

    return _lobpcg(A, B, n, K, seed, tol, maxiter)


# ----------------------------------------------------------------------------- one job
def run_job(ds_key, seed, args, tag, thr, prog, wd):
    name, K = DATASETS[ds_key]
    part = os.path.join(PARTS, f"{ds_key}__s{seed}__{tag}.csv")
    if os.path.exists(part):
        prog.skip(ds_key, job_kinds(len(args.pis), len(args.lams)))
        say(f"  {name} seed {seed} already done, skipping")
        return
    rows, labs = [], {}

    def run(kind, label, fn, msg=None):
        wd.beat(f"{name} seed {seed} {label}")
        t = time.time()
        with threadpool_limits(limits=thr.threads()):
            out = fn()
        dt = time.time() - t
        prog.step(ds_key, kind, dt, f"{name} seed {seed} {label}" + (f"  {msg(out)}" if msg else ""))
        wd.beat(f"{name} seed {seed} {label} done")
        return out, dt

    (X, y), t_load = run("load", "load data", lambda: load_prepared(ds_key))
    n = len(y)
    base = dict(dataset=name, n=n, K=K, seed=seed, k_neg=K_NEG, m_anchor=M_ANC, k_anchor=K_ANC,
                tol=args.tol, maxiter=args.maxiter, version=VERSION)
    (Zh, aidx, aval, sigma), t_anc = run("anchor", "anchor graph", lambda: build_anchor_graph(X, seed, thr.threads()))
    nj, _ = run("njw", "Anchor-NJW", lambda: solve_anchor_njw(Zh, K, seed),
                lambda r: f"ARI={ARI(y, r['z']):.4f}")
    U0 = nj["U"]
    labs["Anchor-NJW"] = nj["z"]
    common = dict(t_load_s=t_load, t_anc_s=t_anc, anchor_sigma=sigma, t_njw_s=nj["t_solve"] + nj["t_km"])
    rows.append(dict(base, **common, method="Anchor-NJW", err_geom="none", pi_target=np.nan, lam=0.0,
                     ari=ARI(y, nj["z"]), nmi=NMI(y, nj["z"]), t_solve_s=nj["t_solve"], t_kmeans_s=nj["t_km"],
                     eig_resid_max=nj["res"], eig_gap_K=nj["gap"], evals=" ".join(f"{v:.8g}" for v in nj["evals"]),
                     converged=True, n_conv=K, solver="eigh_mxm", status="ok", peak_rss_gb=peak_rss_gb()))

    def check0():
        r = solve_ma(Zh, None, K, 0.0, seed, args.tol, args.maxiter)
        s = np.linalg.svd(nj["V"].T @ r["V"], compute_uv=False) if r["V"] is not None else np.array([0.0])
        r["sin_max"] = float(np.sqrt(max(0.0, 1.0 - float(np.min(s)) ** 2)))
        return r

    c0, _ = run("check0", "lambda=0 check", check0,
                lambda r: f"subspace angle sin={r['sin_max']:.1e} ARI vs NJW labels={ARI(nj['z'], r['z']):.4f}")
    rows.append(dict(base, **common, method="check_lam0_vs_NJW", err_geom="none", pi_target=np.nan, lam=0.0,
                     ari=ARI(y, c0["z"]), nmi=NMI(y, c0["z"]), ari_vs_njw=ARI(nj["z"], c0["z"]),
                     subspace_sin_max=c0["sin_max"], t_solve_s=c0["t_solve"], t_kmeans_s=c0["t_km"],
                     eig_resid_max=c0["res"], eig_iters_or_matvecs=c0["mv"],
                     evals=" ".join(f"{v:.8g}" for v in c0["evals"]), converged=c0["conv"], n_conv=c0["n_conv"],
                     solver="eigsh_SA", status="ok" if c0["conv"] else "no_convergence", peak_rss_gb=peak_rss_gb()))

    max_err = int(round(K_NEG * (1.0 - min(args.pis))))
    near_a, t_na = run("near_a", "Near-a neighbours (original features)", lambda: precompute_near(X, y, max_err))
    near_b, t_nb = run("near_b", "Near-b neighbours (spectral coordinates)", lambda: precompute_near(U0, y, max_err))

    for pi in args.pis:
        def cons():
            return {g: build_constraints(y, pi, g, nb, seed * 10 + sd)
                    for g, nb, sd in (("near_a", near_a, 1), ("near_b", near_b, 2), ("rand", None, 3))}

        C, _ = run("cons", f"pi={pi} build negative edges", cons, lambda c: "realized pi " + " ".join(f"{g}={c[g][3]:.3f}" for g in c))

        def filt():
            return {m: filter_anchor(C[g][0], aidx, aval, U0, y, pg, sg) for m, g, pg, sg in MA_METHODS}

        F, _ = run("filter", f"pi={pi} filter", filt,
                   lambda f: "weighted precision " + " ".join(f"{m.split('-')[0]}={f[m][2]['w_prec']:.3f}"
                                                for m in ("Naive_MA_Rand", "PathGuard-only", "SepGate-only", "P2Sep-Anchor")))
        for m, g, pg, sg in MA_METHODS:
            S, c_dir, e_dir, pia, t_c = C[g]
            Q, t_f, fst = F[m]
            t_cons = t_c + (t_na if g == "near_a" else t_nb if g == "near_b" else 0.0)
            for lam in args.lams:
                r, _ = run("solve", f"π={pi} {m} λ={lam}", lambda: solve_ma(Zh, Q, K, lam, seed, args.tol, args.maxiter),
                           lambda r: f"ARI={ARI(y, r['z']):.4f}" if r["z"] is not None else "did not converge")
                ok = r["z"] is not None
                labs[f"{m}__{g}__pi{pi}__lam{lam}"] = r["z"] if ok else np.full(n, -1)
                rows.append(dict(base, **common, method=m, err_geom=g, pi_target=pi, lam=lam,
                                 n_corr_dir=c_dir, n_err_dir=e_dir, pi_actual=pia,
                                 ari=ARI(y, r["z"]) if ok else np.nan, nmi=NMI(y, r["z"]) if ok else np.nan,
                                 t_cons_s=t_cons, t_filt_s=t_f, t_solve_s=r["t_solve"], t_kmeans_s=r["t_km"],
                                 eig_resid_max=r["res"], eig_iters_or_matvecs=r["mv"],
                                 evals=" ".join(f"{v:.8g}" for v in r["evals"]), converged=r["conv"],
                                 n_conv=r["n_conv"], solver="eigsh_SA",
                                 status="ok" if r["conv"] else "no_convergence", peak_rss_gb=peak_rss_gb(),
                                 **{f"filt_{k}": v for k, v in fst.items()}))
        S, c_dir, e_dir, pia, t_c = C["rand"]
        for kind, bname, fn in (("sponge", "SPONGE_sym", solve_sponge_sym), ("fcsp", "Flexible_CSP", solve_flex_csp)):
            r, _ = run(kind, f"π={pi} {bname}", lambda: fn(Zh, S, K, seed, args.tol, args.maxiter),
                       lambda r: f"ARI={ARI(y, r['z']):.4f} iterations {r['mv']}"
                                 + (f" {r['restarts']} restarts" if r["restarts"] else "")
                                 + ("" if r["conv"] else " tolerance not reached"))
            labs[f"{bname}__rand__pi{pi}"] = r["z"]
            rows.append(dict(base, **common, method=bname, err_geom="rand", pi_target=pi, lam=np.nan,
                             n_corr_dir=c_dir, n_err_dir=e_dir, pi_actual=pia,
                             ari=ARI(y, r["z"]), nmi=NMI(y, r["z"]), t_cons_s=t_c, t_filt_s=0.0,
                             t_solve_s=r["t_solve"], t_kmeans_s=r["t_km"], eig_resid_max=r["res"],
                             eig_resid_lobpcg=r["res_lobpcg"], lobpcg_restarts=r["restarts"],
                             eig_iters_or_matvecs=r["mv"],
                             evals=" ".join(f"{v:.8g}" for v in r["evals"]), converged=r["conv"],
                             n_conv=r["n_conv"], solver="lobpcg",
                             status="ok" if r["conv"] else "no_convergence", peak_rss_gb=peak_rss_gb()))

    rows.append(dict(base, **common, method="PCP", err_geom="rand", status="not_run_dense_reference_impl",
                     mem_est_gb=round(3.0 * n * n * 8.0 / 1024 ** 3, 1)))
    os.makedirs(PARTS, exist_ok=True)
    os.makedirs(LABELS, exist_ok=True)
    lab_path = os.path.join(LABELS, f"{ds_key}__s{seed}__{tag}.npz")
    np.savez_compressed(lab_path + ".tmp.npz", y=y, **{k: np.asarray(v, dtype=np.int16) for k, v in labs.items()})
    os.replace(lab_path + ".tmp.npz", lab_path)
    pd.DataFrame(rows).to_csv(part + ".tmp", index=False)
    os.replace(part + ".tmp", part)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["mnist70k", "fashion70k", "covertype100k", "cifar10_60k"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--lams", nargs="+", type=float, default=[0.05, 0.10])
    ap.add_argument("--pis", nargs="+", type=float, default=[0.70, 0.90])
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--maxiter", type=int, default=3000)
    args = ap.parse_args()

    try:
        os.nice(10)
    except Exception:
        pass
    ncpu = os.cpu_count() or 2
    base_threads = max(1, ncpu - 4)
    thr = Throttle(base_threads)
    tag = (f"lam{'-'.join(f'{v:g}' for v in args.lams)}_pi{'-'.join(f'{v:g}' for v in args.pis)}"
           f"_k{K_NEG}_tol{args.tol:g}_it{args.maxiter}_{CALC_TAG}")
    os.makedirs(PARTS, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    env = dict(version=VERSION, start=time.strftime("%Y-%m-%d %H:%M:%S"), cpu_count=ncpu, thread_limit=base_threads,
               python=sys.version, platform=platform.platform(), args=vars(args), tag=tag,
               numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__)
    with open(os.path.join(OUT, f"env_{stamp}.json"), "w") as f:
        json.dump(env, f, ensure_ascii=False, indent=1)

    jobs = [(ds, s) for ds in args.datasets for s in args.seeds]
    kinds = job_kinds(len(args.pis), len(args.lams))
    prog = Progress([(ds, k) for ds, _ in jobs for k in kinds], thr)
    wd = Watchdog(STALL_S)
    wd.start()
    say(f"version {VERSION}  CPU cores {ncpu}  thread limit {base_threads} (halved while the machine is busy)")
    say(f"{len(jobs)} jobs, {prog.total} steps  setting {tag}")
    for i, (ds, s) in enumerate(jobs, 1):
        say(f"== job {i}/{len(jobs)}: {DATASETS[ds][0]} seed {s}")
        try:
            run_job(ds, s, args, tag, thr, prog, wd)
        except Exception as e:
            traceback.print_exc()
            say(f"{DATASETS[ds][0]} seed {s} error: {e!r}")
            say("finished work is saved; re-running the same command resumes from the checkpoint")
            sys.exit(1)

    parts = sorted(glob.glob(os.path.join(PARTS, f"*__{tag}.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    all_csv = os.path.join(OUT, f"anchor_v3_all_runs_{stamp}.csv")
    df.to_csv(all_csv, index=False)
    ok = df[df.method != "PCP"]
    summ = (ok.groupby(["dataset", "method", "err_geom", "pi_target", "lam"], dropna=False)
            .agg(ari_mean=("ari", "mean"), ari_sd=("ari", "std"), nmi_mean=("nmi", "mean"), n_seeds=("seed", "nunique"),
                 n_not_converged=("converged", lambda c: int((~c.astype(bool)).sum())),
                 t_solve_mean_s=("t_solve_s", "mean"))
            .reset_index())
    summ.to_csv(os.path.join(OUT, f"anchor_v3_summary_{stamp}.csv"), index=False)
    say(f"aggregated: {all_csv} ({len(df)} rows)")
    zpath = os.path.join(HERE, f"anchor_v3_results_{stamp}.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for fn in files:
                if not fn.endswith(".tmp") and ".tmp." not in fn:
                    p = os.path.join(root, fn)
                    z.write(p, os.path.relpath(p, HERE))
    say("all done")
    say(f"result archive: {zpath}")
    say("done")


if __name__ == "__main__":
    main()
