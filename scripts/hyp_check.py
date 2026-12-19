"""How often the condition h_i < lambda_min(H2) holds in the 3,960 main-experiment settings.
The main operator P = I + N is positive semidefinite, so H2 = V_perp^T (L+ + lambda P) V_perp >= diag(mu_{N+1}, ...) >= mu_{N+1} I.
Hence if h_K < mu_{N+1} (checkable from the positive-graph spectrum alone), the condition holds for all i = 1..K.
h_K is already stored in the main-experiment records (evK_band30 / evK_band100); this script only adds mu_{N+1} of L+ for each dataset."""
import importlib.util, json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
_s = importlib.util.spec_from_file_location("lv", os.path.join(os.path.dirname(os.path.abspath(__file__)), "locon_validate.py"))
lv = importlib.util.module_from_spec(_s); _s.loader.exec_module(lv)
PREP = "./work/run_v2/data/prep"
out = {}
for d in sorted(os.listdir(PREP)):
    meta = json.load(open(os.path.join(PREP, d, "meta.json")))
    n, K, name = meta["n"], meta["K"], meta["name"]
    _, Xv, y, order, _ = lv.load_prep(os.path.join(PREP, d))
    r = np.repeat(np.arange(n), lv.KP)
    Ap = lv.sym(r, np.asarray(order[:, :lv.KP]).ravel(), np.ones(n * lv.KP), n)
    Lp = (sp.eye(n, format="csr") - lv.norm_own(Ap)).tocsr()
    k = min(n - 1, K + 101)
    if n <= 2500:
        mu = eigh(Lp.toarray(), eigvals_only=True, subset_by_index=[0, k - 1])
    else:
        mu = np.sort(eigsh(Lp.tocsc(), k=k, sigma=-1e-3, which="LM", v0=np.random.RandomState(0).normal(size=n))[0])
    out[name] = dict(n=n, K=K, mu_K=float(mu[K - 1]), mu_N30p1=float(mu[min(K + 30, k - 1)]), mu_N100p1=float(mu[min(K + 100, k - 1)]))
    print(name, out[name], flush=True)
json.dump(out, open("./work/band_checks/mu_band.json", "w"), indent=1)
