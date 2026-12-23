"""10-seed validation of the key comparison (reviewer follow-up).

Scenarios: ideal_shots64, noisy_shots64, noisy_exact, parity_task, low_shot_s4.
Seeds 0..9; seeds 5..9 were never used in the earlier exploratory runs.
RNG streams for seeds 0..4 coincide with the original runners (paired design).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_policy as qp  # noqa: E402
from optimizers import train  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SEEDS = list(range(10))

QNA_BASE = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5,
                lam_min=0.005, eta_max=1.0, backtrack=True)
METHODS = {
    "PG-Adam": ("pg_adam", dict(lr=0.03)),
    "QNG lam=0.001": ("qng", dict(lr=1.0, lam_fixed=0.001, adaptive=False, use_tr=False, backtrack=False)),
    "QNG lam=0.005": ("qng", dict(lr=1.0, lam_fixed=0.005, adaptive=False, use_tr=False, backtrack=False)),
    "QNG lam=0.02": ("qng", dict(lr=1.0, lam_fixed=0.02, adaptive=False, use_tr=False, backtrack=False)),
    "QNG lam=0.05": ("qng", dict(lr=1.0, lam_fixed=0.05, adaptive=False, use_tr=False, backtrack=False)),
    "CFIM lam=0.20": ("cfim", dict(lr=1.0, lam_fixed=0.2, adaptive=False, use_tr=False, backtrack=False)),
    "QNA-TR legacy": ("qnpg_adapt", dict(QNA_BASE, snr_mode="ratio", lam_max=0.5, snr0=1.0)),
    "QNA-v2 debiased": ("qnpg_adapt", dict(QNA_BASE, snr_mode="debiased", lam_max=0.05, snr0=0.5)),
}
METHOD_ORDER = list(METHODS.keys())

SCEN = {
    "ideal_shots64": dict(group="core", rng_mode="core", rng_key="ideal_shots64", p=0.0, shots=64, layers=3, steps=180, mapping="contiguous"),
    "noisy_shots64": dict(group="core", rng_mode="core", rng_key="noisy_shots64", p=0.05, shots=64, layers=3, steps=180, mapping="contiguous"),
    "noisy_exact": dict(group="core", rng_mode="core", rng_key="noisy_exact", p=0.05, shots=None, layers=3, steps=180, mapping="contiguous"),
    "parity_task": dict(group="extended", rng_mode="extended", rng_key="parity_task", p=0.05, shots=64, layers=3, steps=180, mapping="parity"),
    "low_shot_s4": dict(group="extended", rng_mode="extended", rng_key="low_shot_sweep", p=0.05, shots=4, layers=3, steps=160, mapping="contiguous"),
}
SCEN_ORDER = list(SCEN.keys())


def run_one(task):
    name, method, seed = task["scenario"], task["method"], task["seed"]
    d = SCEN[name]
    pol = qp.PQCPolicy(n=3, layers=d["layers"], p_noise=d["p"], action_mapping=d["mapping"], n_actions=4)
    ctx, R = qp.make_contexts(), qp.make_rewards()
    if d["rng_mode"] == "core":
        theta0 = np.random.default_rng(1000 + seed).normal(0.0, 0.3, pol.n_params)
        rng = np.random.default_rng(2000 + 37 * seed + 7 * len(d["rng_key"]))
    else:
        theta0 = np.random.default_rng(3000 + seed).normal(0.0, 0.3, pol.n_params)
        code = sum(ord(ch) for ch in d["rng_key"])
        rng = np.random.default_rng(7000 + 41 * seed + 13 * code + 17 * d["layers"] + 19 * d["shots"] + int(round(100 * d["p"])))
    mkey, cfg = METHODS[method]
    idx = SCEN_ORDER.index(name) + 1
    t0 = time.time()
    _, hist = train(pol, theta0, mkey, ctx, R, steps=d["steps"], shots=d["shots"], rng=rng, config=cfg)
    J = np.array(hist["J"])
    # paired RNG streams are specific to seed+scenario; identical across methods
    return dict(scenario=name, method=method, seed=seed, final_J=float(J[-1]), best_J=float(J.max()),
                auc_25=float(np.trapezoid(J[:26], dx=1.0) / 25.0),
                auc_50=float(np.trapezoid(J[:51], dx=1.0) / 50.0),
                auc_100=float(np.trapezoid(J[:101], dx=1.0) / 100.0),
                J_at_25=float(J[25]), J_at_50=float(J[50]),
                median_lam_first5=float(np.median(hist["lam"][:5])),
                median_lam_last30=float(np.median(hist["lam"][-30:])),
                mean_eta=float(np.mean(hist["eta"][1:])), max_kl=float(np.max(hist["kl_step"])),
                elapsed_s=time.time() - t0, J_history=[float(x) for x in J])


def main():
    tasks = [dict(scenario=s, method=m, seed=seed) for s in SCEN_ORDER for m in METHOD_ORDER for seed in SEEDS]
    print(f"Launching {len(tasks)} 10-seed validation runs...", flush=True)
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if i % 40 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} ({time.time()-t0:.1f}s)", flush=True)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    res.sort(key=lambda r: (SCEN_ORDER.index(r["scenario"]), order[r["method"]], r["seed"]))
    with open(os.path.join(RESULTS, "validation_10seeds_results.json"), "w") as f:
        json.dump({"methods": {k: v[1] for k, v in METHODS.items()}, "results": res}, f, indent=1)

    lines = ["10-seed validation (mean over seeds 0..9)"]
    for name in SCEN_ORDER:
        lines.append(f"\n=== {name} ===")
        lines.append(f"{'method':20s} {'AUC25':>9s} {'Jfinal':>9s} {'J@25':>9s}")
        for m in METHOD_ORDER:
            rs = [r for r in res if r["scenario"] == name and r["method"] == m]
            lines.append(f"{m:20s} {np.mean([r['auc_25'] for r in rs]):9.4f} {np.mean([r['final_J'] for r in rs]):9.4f} "
                         f"{np.mean([r['J_at_25'] for r in rs]):9.4f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "validation_10seeds_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
