#!/usr/bin/env python3
"""Score-factor ablation of the votes-only constraint generator: 12 OpenML datasets x 5 seeds x 10 variants x 6 lambdas (CPU)."""
import argparse
import json
import os
import platform
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutTimeout, as_completed
import multiprocessing as mp

VERSION = "locon_ablation_real v2 (2026-12-14, +locality and votes-only variants)"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
STALL_S = 30 * 60
SEEDS = range(5)


def say(msg):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="quick test on Iris and Wine with two seeds")
    args = ap.parse_args()
    say(f"version: {VERSION}")
    import numpy as np
    import ablation_core as core
    lv = core.lv
    out = os.path.join(HERE, "results_selftest" if args.selftest else "results")
    os.makedirs(out, exist_ok=True)
    ncpu = os.cpu_count() or 2
    W = max(1, min(8, (ncpu - 4) // 2)) if ncpu > 4 else 1
    env = dict(version=VERSION, reference=lv.VERSION, start=time.strftime("%Y-%m-%d %H:%M:%S"), cpu_count=ncpu,
               workers=W, python=sys.version, platform=platform.platform())
    for mod in ("numpy", "scipy", "sklearn", "pandas", "threadpoolctl"):
        env[mod] = __import__(mod).__version__
    json.dump(env, open(os.path.join(out, "env.json"), "w"), ensure_ascii=False, indent=1)

    say("\n[1/3] download and preprocessing")
    if args.selftest:
        dsets = [d for d in lv.dev_datasets() if d["name"] in ("Iris", "Wine")]
        failed = []
    else:
        dsets, failed = lv.heldout_datasets()
        dsets = [d for d in dsets if d["kind"] == "tabular"]
        failed = [f for f in failed if not f[0].endswith("-R50")]
    dirs = []
    for i, ds in enumerate(dsets, 1):
        say(f"  [{i}/{len(dsets)}] {ds['name']} (n={len(ds['y'])}, K={ds['K']})")
        try:
            dirs.append(lv.prepare(ds))
        except Exception as e:
            failed.append((ds["name"], repr(e)))
            say(f"    preprocessing failed, skipped: {e!r}")
    if not dirs:
        say("no dataset available; exiting")
        return 2

    say("\n[2/3] ablation")
    seeds = range(2) if args.selftest else SEEDS
    jobs = []
    for d in dirs:
        meta = json.load(open(os.path.join(d, "meta.json")))
        for s in seeds:
            jobs.append((meta["n"] ** 1.6 * (1 + meta["K"] / 10), d, s))
    jobs.sort(key=lambda x: -x[0])
    say(f"  {len(jobs)} jobs, {W} in parallel")
    t0, done, errors, checks = time.time(), 0, [], {}
    cost_total, cost_done = sum(j[0] for j in jobs), 0.0
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(W, mp_context=ctx) as ex:
        futs = {ex.submit(core.task, d, s, out): (c, d, s) for c, d, s in jobs}
        try:
            for f in as_completed(futs, timeout=STALL_S if len(futs) else None):
                c, d, s = futs[f]
                name = os.path.basename(d)
                done += 1
                cost_done += c
                try:
                    _, dt, chk = f.result()
                    if s == 0:
                        checks[name] = chk
                except Exception as e:
                    errors.append((name, s, repr(e)))
                    say(f"    {name} s{s} failed: {e!r}")
                    traceback.print_exc()
                    dt = 0.0
                el = time.time() - t0
                left = el / max(cost_done, 1e-9) * (cost_total - cost_done) / 60
                say(f"  [{done}/{len(jobs)}] {name} s{s} {dt:.1f} s | ETA {left:.1f} min")
        except FutTimeout:
            say(f"  no job finished within {STALL_S // 60} min; assuming a stall. Finished jobs are saved; exiting")
            for f in futs:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            return 3

    say("\n[3/3] aggregation")
    bad = {k: v for k, v in checks.items() if v is False}
    env.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), failed_datasets=failed, task_errors=errors,
               reference_check_seed0=checks)
    json.dump(env, open(os.path.join(out, "env.json"), "w"), ensure_ascii=False, indent=1, default=str)
    S, M = core.summarize(out)
    import pandas as pd
    pd.set_option("display.width", 200)
    say(S[S.lam == "lam*"][["variant", "n_datasets", "mean_dARI", "W", "T", "L", "wilcoxon_p"]].round(4).to_string(index=False))
    if bad:
        say(f"  note: datasets whose full-version negative edges differ from the reference implementation: {list(bad)}")
    if failed:
        say(f"  skipped datasets: {[f[0] for f in failed]}")
    stamp = time.strftime("%Y%m%d_%H%M")
    zpath = os.path.join(HERE, f"locon_ablation_real_results_{stamp}{'_selftest' if args.selftest else ''}.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for fn in files:
                p = os.path.join(root, fn)
                z.write(p, os.path.relpath(p, HERE))
    say(f"\nresult archive: {zpath}")
    say("done")
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        say("exited on error; finished parts are saved. Re-running the same command resumes from the checkpoint")
        sys.exit(1)
