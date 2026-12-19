"""LoCoN score-factor ablation: FULL vs NO_VOTE / NO_GATE / NO_DECAY / CAP200 (same as the dev run of 2026-12-14)."""
import os
import time
import importlib.util

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("lv", os.path.join(HERE, "locon_validate.py"))
lv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lv)
if not lv.VERSION.startswith("locon_v2_validate v3"):
    raise SystemExit(f"locon_validate.py is not v3: {lv.VERSION}")

LAMS = [0.05, 0.1, 0.2, 0.5, 1.0]
# FULL = the ORIG generator: votes x spectral gate x distance decay, mid-range window [k+, floor(1.5n/K)).
# One-factor removals: NO_VOTE, NO_GATE, NO_DECAY. Window changes: CAP200 (window capped at rank 200),
# GLOBAL (every non-positive point is a candidate), FARWIN (the farthest window of the same size),
# RANDPOOL (a random pool of the same size drawn from the whole data set).
# Simplified method (votes only): SIMPLE (mid-range window), SIMPLE_RANDPOOL (random pool).
VARIANTS = ["FULL", "NO_VOTE", "NO_GATE", "NO_DECAY", "CAP200", "GLOBAL", "FARWIN", "RANDPOOL",
            "SIMPLE", "SIMPLE_RANDPOOL"]
CAP = 200


def _window(n, K, variant):
    KP, KN, ETA = lv.KP, lv.KN, lv.ETA
    hi = min(n - 1, max(KP + 1 + KN, int(np.floor(ETA * n / K))))
    L = hi - KP
    if variant == "CAP200":
        hi = min(hi, CAP)
        return KP, hi
    if variant == "GLOBAL":
        return KP, n - 1
    if variant == "FARWIN":
        return max(KP, n - 1 - L), n - 1
    return KP, hi          # FULL, NO_*, SIMPLE; RANDPOOL variants use (KP, n-1) as the pool and L as its size


def score_graph(order, views, nj, n, K, variant, seed=0):
    """Same scoring as annulus_graphs() ORIG, with one factor removed or the candidate window changed."""
    KP, KN = lv.KP, lv.KN
    lo, hi = _window(n, K, variant)
    rand = variant in ("RANDPOOL", "SIMPLE_RANDPOOL")
    L = hi - lo
    dec = 1 - 0.25 * np.arange(L) / max(1, L - 1)
    U0 = nj["U0"]
    rr, cc, ww = [], [], []
    B = max(16, min(int(2e7 // max(1, L * max(K, 1))), int(2e7 // n)))
    for a in range(0, n, B):
        b = min(n, a + B)
        rows = np.arange(a, b)
        if rand:
            pool = n - 1 - KP
            rng = np.random.RandomState(seed * 1000003 + a)
            keys = rng.random_sample((b - a, pool))
            pick = np.sort(np.argpartition(keys, L - 1, axis=1)[:, :L], axis=1)
            C = np.take_along_axis(np.asarray(order[a:b, KP:n - 1]), pick, axis=1)
        else:
            C = np.asarray(order[a:b, lo:hi])
        V = np.zeros(C.shape, float)
        for v in views:
            V += (v[C] != v[rows, None])
        c = V / 4.0
        g = np.clip(0.5 * (1 + np.einsum("bk,blk->bl", U0[rows], U0[C])), 0.1, 1.0)
        if variant == "NO_VOTE":
            sc = g * dec
        elif variant == "NO_GATE":
            sc = c * dec
        elif variant == "NO_DECAY":
            sc = c * g
        elif variant in ("SIMPLE", "SIMPLE_RANDPOOL"):
            sc = c
        else:
            sc = c * g * dec
        top = np.argsort(-sc, axis=1, kind="stable")[:, :KN]
        w = np.maximum(np.take_along_axis(sc, top, axis=1), 1e-4)
        rr.append(np.repeat(rows, KN))
        cc.append(np.take_along_axis(C, top, axis=1).ravel())
        ww.append(w.ravel())
    return np.concatenate(rr), np.concatenate(cc), np.concatenate(ww), hi if not rand else -1


def pairset(r, c):
    a, b = np.minimum(r, c), np.maximum(r, c)
    return set(zip(a.tolist(), b.tolist()))


def task(prep_dir, seed, out_dir, variants=None):
    variants = variants or VARIANTS
    from threadpoolctl import threadpool_limits
    from sklearn.metrics import adjusted_rand_score as ARI
    from sklearn.metrics import normalized_mutual_info_score as NMI
    import pandas as pd
    dname = os.path.basename(prep_dir)
    part = os.path.join(out_dir, "parts", f"{dname}__s{seed}.csv")
    if os.path.exists(part):
        return part, 0.0, "skip"
    t_all = time.time()
    with threadpool_limits(1):
        meta, Xv, y, order, ward = lv.load_prep(prep_dir)
        n, K = meta["n"], meta["K"]
        t0 = time.time()
        nj = lv.njw(order, n, K, seed)
        t_njw = time.time() - t0
        z0 = nj["z"]
        a0, m0 = ARI(y, z0), NMI(y, z0)
        t0 = time.time()
        views = lv.views_for(Xv, ward, z0, K, seed)
        t_views = time.time() - t0
        graphs, tg = {}, {}
        for v in variants:
            t0 = time.time()
            graphs[v] = score_graph(order, views, nj, n, K, v, seed)
            tg[v] = time.time() - t0
        check = None
        if seed == 0:
            ref, _ = lv.annulus_graphs(order, views, nj, n, K)
            r0, c0, w0 = ref["ORIG"]
            r1, c1, w1, _ = graphs["FULL"]
            check = bool(np.array_equal(r0, r1) and np.array_equal(c0, c1) and np.allclose(w0, w1, atol=0, rtol=1e-12))
        full_set = pairset(graphs["FULL"][0], graphs["FULL"][1])
        lam_star = float(np.clip(nj["gap"] / 2.0, 0.04, 0.10))
        recs, labels = [], {"y": np.asarray(y), "NJW": z0}
        base = dict(dataset=meta["name"], group=meta["group"], n=n, K=K, seed=seed, ari_njw=a0, nmi_njw=m0,
                    gap=nj["gap"], lam_star=lam_star, t_njw_s=t_njw, t_views_s=t_views, full_equals_reference=check)
        recs.append(dict(base, variant="NJW", lam=0.0, lam_kind="-", ari=a0, nmi=m0, U=0.0, U_nmi=0.0))
        for v in variants:
            r, c, w, hi = graphs[v]
            st = lv.graph_stats(r, c, w, y, z0, n)
            s = pairset(r, c)
            jac = len(s & full_set) / max(1, len(s | full_set))
            N = lv.norm_own(lv.sym(r, c, w, n))
            for lam, kind in [(x, "fixed") for x in LAMS] + [(lam_star, "star")]:
                t0 = time.time()
                M = lv.operator(nj["Lp"], N, lam, n)
                ev, V = lv.eig_std(M, K + 1, seed, n)
                U = V[:, :K]
                z = lv.kmeans(U, K, seed)
                res = float(np.max(np.linalg.norm(M @ V - V * ev, axis=0)))
                a, m = ARI(y, z), NMI(y, z)
                recs.append(dict(base, variant=v, lam=lam, lam_kind=kind, hi=hi, ari=a, nmi=m, U=a - a0, U_nmi=m - m0,
                                 trivial_kept=float(np.linalg.norm(U.T @ nj["t"])), eig_resid_max=res,
                                 evals=";".join(f"{x:.6g}" for x in ev), jaccard_vs_full=jac,
                                 t_graph_s=tg[v], t_solve_s=time.time() - t0,
                                 **{f"g_{k}": val for k, val in st.items()}))
                labels[f"{v}_{kind}_{lam:.4f}"] = z.astype(np.int16)
        os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "labels", f"{dname}__s{seed}.npz"), **labels)
        os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
        pd.DataFrame(recs).to_csv(part + ".tmp", index=False)
        os.replace(part + ".tmp", part)
    return part, time.time() - t_all, check


def summarize(out_dir, real_names=None):
    """Each variant vs FULL, per lambda: mean diff over datasets (seed-averaged), W/T/L, Wilcoxon."""
    import glob
    import pandas as pd
    from scipy.stats import wilcoxon
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out_dir, "parts", "*.csv")))], ignore_index=True)
    df.to_csv(os.path.join(out_dir, "ablation_all_runs.csv"), index=False)
    v = df[df.variant != "NJW"].copy()
    v["lamkey"] = np.where(v.lam_kind == "star", "lam*", v.lam.map(lambda x: f"{x:g}"))
    g = v.groupby(["dataset", "variant", "lamkey"]).agg(U=("U", "mean"), U_nmi=("U_nmi", "mean"), hi=("hi", "first"),
                                                         jac=("jaccard_vs_full", "mean"), prec=("g_prec_u", "mean")).reset_index()
    full = g[g.variant == "FULL"].set_index(["dataset", "lamkey"])
    rows = []
    for var in [x for x in VARIANTS if x != "FULL" and x in set(g.variant)]:
        sub = g[g.variant == var].set_index(["dataset", "lamkey"])
        for lk in ["lam*", "0.05", "0.1", "0.2", "0.5", "1"]:
            a = sub.xs(lk, level="lamkey")
            b = full.xs(lk, level="lamkey")
            ds = list(a.index)
            if var == "CAP200":
                ds = [d for d in ds if a.loc[d, "hi"] < b.loc[d, "hi"]]
            if not ds:
                continue
            diff = a.loc[ds, "U"] - b.loc[ds, "U"]
            dn = a.loc[ds, "U_nmi"] - b.loc[ds, "U_nmi"]
            w = int((diff > 0.001).sum())
            l_ = int((diff < -0.001).sum())
            nz = diff[diff.abs() > 1e-12]
            p = wilcoxon(nz).pvalue if len(nz) >= 5 else np.nan
            rows.append(dict(variant=var, lam=lk, n_datasets=len(ds), mean_dARI=diff.mean(), median_dARI=diff.median(),
                             mean_dNMI=dn.mean(), W=w, T=len(ds) - w - l_, L=l_, wilcoxon_p=p,
                             worst=diff.min(), worst_ds=diff.idxmin(), best=diff.max(), best_ds=diff.idxmax(),
                             mean_prec=a.loc[ds, "prec"].mean(), full_prec=b.loc[ds, "prec"].mean(),
                             mean_jaccard_vs_full=a.loc[ds, "jac"].mean()))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out_dir, "ablation_summary_vs_full.csv"), index=False)
    M = g.pivot_table(index="variant", columns="lamkey", values="U", aggfunc="mean")
    M.to_csv(os.path.join(out_dir, "mean_U_by_variant.csv"))
    return S, M
