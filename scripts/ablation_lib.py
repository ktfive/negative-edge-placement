
import os, sys, json, time, importlib.util
import numpy as np
LV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locon_validate.py")
spec = importlib.util.spec_from_file_location("lv", LV_PATH)
lv = importlib.util.module_from_spec(spec); spec.loader.exec_module(lv)
assert lv.VERSION.startswith("locon_v2_validate v3"), lv.VERSION
PREP = "./work/run_dev/data/prep"
OUT = os.path.abspath("locon_ablation")
LAMS = [0.05, 0.1, 0.2, 0.5, 1.0]
VARIANTS = ["FULL", "NO_VOTE", "NO_GATE", "NO_DECAY", "CAP200"]
CAP = 200

def score_graph(order, views, nj, n, K, variant):
    KP, KN, ETA = lv.KP, lv.KN, lv.ETA
    hi = min(n - 1, max(KP + 1 + KN, int(np.floor(ETA * n / K))))
    if variant == "CAP200":
        hi = min(hi, CAP)
    L = hi - KP
    dec = 1 - 0.25 * np.arange(L) / max(1, L - 1)
    U0 = nj["U0"]
    rr, cc, ww = [], [], []
    B = max(16, min(int(2e7 // max(1, L * max(K, 1))), int(2e7 // n)))
    for a in range(0, n, B):
        b = min(n, a + B)
        C = np.asarray(order[a:b, KP:hi])
        rows = np.arange(a, b)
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
        else:
            sc = c * g * dec
        top = np.argsort(-sc, axis=1, kind="stable")[:, :KN]
        w = np.maximum(np.take_along_axis(sc, top, axis=1), 1e-4)
        rr.append(np.repeat(rows, KN)); cc.append(np.take_along_axis(C, top, axis=1).ravel()); ww.append(w.ravel())
    return np.concatenate(rr), np.concatenate(cc), np.concatenate(ww), hi

def pairset(r, c):
    a, b = np.minimum(r, c), np.maximum(r, c)
    return set(zip(a.tolist(), b.tolist()))

def task(dname, seed):
    from threadpoolctl import threadpool_limits
    from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
    import pandas as pd
    part = os.path.join(OUT, "parts", f"{dname}__s{seed}.csv")
    if os.path.exists(part):
        return part, 0.0, "skip"
    t_all = time.time()
    with threadpool_limits(1):
        d = os.path.join(PREP, dname)
        meta, Xv, y, order, ward = lv.load_prep(d)
        n, K = meta["n"], meta["K"]
        t0 = time.time(); nj = lv.njw(order, n, K, seed); t_njw = time.time() - t0
        z0 = nj["z"]; a0, m0 = ARI(y, z0), NMI(y, z0)
        t0 = time.time(); views = lv.views_for(Xv, ward, z0, K, seed); t_views = time.time() - t0
        check = None
        graphs, tg = {}, {}
        for v in VARIANTS:
            t0 = time.time(); graphs[v] = score_graph(order, views, nj, n, K, v); tg[v] = time.time() - t0
        if seed == 0:
            ref, _ = lv.annulus_graphs(order, views, nj, n, K)
            r0, c0, w0 = ref["ORIG"]; r1, c1, w1, _ = graphs["FULL"]
            check = bool(np.array_equal(r0, r1) and np.array_equal(c0, c1) and np.allclose(w0, w1, atol=0, rtol=1e-12))
        full_set = pairset(graphs["FULL"][0], graphs["FULL"][1])
        lam_star = float(np.clip(nj["gap"] / 2.0, 0.04, 0.10))
        recs, labels = [], {"y": np.asarray(y), "NJW": z0}
        base = dict(dataset=meta["name"], group=meta["group"], n=n, K=K, seed=seed, ari_njw=a0, nmi_njw=m0,
                    gap=nj["gap"], lam_star=lam_star, t_njw_s=t_njw, t_views_s=t_views, full_equals_reference=check)
        recs.append(dict(base, variant="NJW", lam=0.0, lam_kind="-", ari=a0, nmi=m0, U=0.0, U_nmi=0.0))
        for v in VARIANTS:
            r, c, w, hi = graphs[v]
            st = lv.graph_stats(r, c, w, y, z0, n)
            s = pairset(r, c)
            jac = len(s & full_set) / max(1, len(s | full_set))
            N = lv.norm_own(lv.sym(r, c, w, n))
            for lam, kind in [(l, "fixed") for l in LAMS] + [(lam_star, "star")]:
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
        os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
        np.savez_compressed(os.path.join(OUT, "labels", f"{dname}__s{seed}.npz"), **labels)
        os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
        pd.DataFrame(recs).to_csv(part + ".tmp", index=False); os.replace(part + ".tmp", part)
    return part, time.time() - t_all, check
