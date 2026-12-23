"""
Fair baseline suite for the reviewer follow-up (v0.4).

Adds: classical-FIM natural gradient (cfim), QNG+TR with fixed damping,
cosine/exponential step-size schedules, legacy QNA-TR, and QNA-v2 variants
with the debiased SNR estimator and recalibrated damping bounds.

Scenarios and RNG streams match run_lambda_grid.py / run_extended_experiments.py
so results are paired by seed with the fixed-lambda grid.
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
from run_lambda_grid import SCENARIOS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

QNA_BASE = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5,
                lam_min=0.005, eta_max=1.0, backtrack=True)

METHODS = {
    # classical FIM natural gradient
    "CFIM lam=0.05": ("cfim", dict(lr=1.0, lam_fixed=0.05, adaptive=False, use_tr=False, backtrack=False)),
    "CFIM lam=0.20": ("cfim", dict(lr=1.0, lam_fixed=0.2, adaptive=False, use_tr=False, backtrack=False)),
    "CFIM lam=0.50": ("cfim", dict(lr=1.0, lam_fixed=0.5, adaptive=False, use_tr=False, backtrack=False)),
    # QNG with fixed damping + trust region
    "QNG+TR lam=0.005": ("qng", dict(lr=1.0, lam_fixed=0.005, adaptive=False, use_tr=True,
                                     eps_tr=0.2, delta_fs=0.5, eta_max=1.0, backtrack=True)),
    "QNG+TR lam=0.02": ("qng", dict(lr=1.0, lam_fixed=0.02, adaptive=False, use_tr=True,
                                    eps_tr=0.2, delta_fs=0.5, eta_max=1.0, backtrack=True)),
    # step-size schedules with fixed damping
    "QNG cos lam=0.02": ("qng", dict(lr=1.0, lam_fixed=0.02, adaptive=False, use_tr=False, backtrack=False,
                                     eta_schedule="cosine", eta_floor=0.1)),
    "QNG exp lam=0.02": ("qng", dict(lr=1.0, lam_fixed=0.02, adaptive=False, use_tr=False, backtrack=False,
                                     eta_schedule="exp", eta_decay=0.99)),
    # legacy QNA-TR (biased ratio SNR, lambda_max=0.5)
    "QNA-TR legacy": ("qnpg_adapt", dict(QNA_BASE, snr_mode="ratio", lam_max=0.5, snr0=1.0)),
    # debiased SNR variants
    "QNA-v2 lam_max=0.05 s0=0.5": ("qnpg_adapt", dict(QNA_BASE, snr_mode="debiased", lam_max=0.05, snr0=0.5)),
    "QNA-v2 lam_max=0.02 s0=0.5": ("qnpg_adapt", dict(QNA_BASE, snr_mode="debiased", lam_max=0.02, snr0=0.5)),
    "QNA-v2 lam_max=0.10 s0=1.0": ("qnpg_adapt", dict(QNA_BASE, snr_mode="debiased", lam_max=0.1, snr0=1.0)),
}
METHOD_ORDER = list(METHODS.keys())

SCEN_NAMES = ["ideal_shots64", "noisy_shots64", "noisy_exact", "parity_task",
              "low_shot_s4", "noise_p012", "depth_l7", "stress_l5_p008"]


def run_one(task):
    name = task["scenario"]
    seed = task["seed"]
    method = task["method"]
    d = SCENARIOS[name]
    pol = qp.PQCPolicy(n=3, layers=d["layers"], p_noise=d["p"], action_mapping=d["action_mapping"], n_actions=4)
    ctx, R = qp.make_contexts(), qp.make_rewards()
    theta0 = np.random.default_rng(1000 + seed).normal(0.0, 0.3, pol.n_params) if d["group"] in ("core", "stress") \
        else np.random.default_rng(3000 + seed).normal(0.0, 0.3, pol.n_params)
    if d["rng_mode"] == "core":
        rng = np.random.default_rng(2000 + 37 * seed + 7 * len(d["rng_key"]))
    elif d["rng_mode"] == "stress":
        rng = np.random.default_rng(2000 + 37 * seed + 7 * len("deep_noisy_shots64"))
    else:
        code = sum(ord(ch) for ch in d["rng_key"])
        rng = np.random.default_rng(7000 + 41 * seed + 13 * code + 17 * d["layers"] + 19 * d["shots"] +
                                    int(round(100 * d["p"])))
    mkey, cfg = METHODS[method]
    t0 = time.time()
    _, hist = train(pol, theta0, mkey, ctx, R, steps=d["steps"], shots=d["shots"], rng=rng, config=cfg)
    J = np.array(hist["J"])
    return dict(scenario=name, group=d["group"], method=method, seed=seed,
                final_J=float(J[-1]), best_J=float(J.max()),
                auc_25=float(np.trapezoid(J[:26], dx=1.0) / 25.0),
                auc_50=float(np.trapezoid(J[:51], dx=1.0) / 50.0),
                auc_100=float(np.trapezoid(J[:101], dx=1.0) / 100.0),
                J_at_25=float(J[25]), J_at_50=float(J[50]),
                median_lam_first5=float(np.median(hist["lam"][:5])),
                median_lam_last30=float(np.median(hist["lam"][-30:])),
                mean_eta=float(np.mean(hist["eta"][1:])), max_kl=float(np.max(hist["kl_step"])),
                elapsed_s=time.time() - t0,
                J_history=[float(x) for x in J])


def main():
    tasks = []
    for name in SCEN_NAMES:
        for m in METHOD_ORDER:
            for seed in range(SCENARIOS[name]["seeds"]):
                tasks.append(dict(scenario=name, method=m, seed=seed))
    print(f"Launching {len(tasks)} fair-baseline runs...", flush=True)
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if i % 40 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} ({time.time()-t0:.1f}s)", flush=True)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    res.sort(key=lambda r: (SCEN_NAMES.index(r["scenario"]), order[r["method"]], r["seed"]))
    with open(os.path.join(RESULTS, "fair_baselines_results.json"), "w") as f:
        json.dump({"methods": {k: v[1] for k, v in METHODS.items()}, "results": res}, f, indent=1)

    lines = ["Fair baselines (eta=1 for fixed-QNG unless schedule; mean over seeds)"]
    for name in SCEN_NAMES:
        lines.append(f"\n=== {name} (seeds={SCENARIOS[name]['seeds']}, steps={SCENARIOS[name]['steps']}) ===")
        lines.append(f"{'method':28s} {'AUC25':>8s} {'Jfinal':>8s} {'lam_first':>9s} {'lam_end':>8s} {'eta':>5s}")
        for m in METHOD_ORDER:
            rs = [r for r in res if r["scenario"] == name and r["method"] == m]
            lines.append(f"{m:28s} {np.mean([r['auc_25'] for r in rs]):8.4f} {np.mean([r['final_J'] for r in rs]):8.4f} "
                         f"{np.mean([r['median_lam_first5'] for r in rs]):9.3f} {np.mean([r['median_lam_last30'] for r in rs]):8.3f} "
                         f"{np.mean([r['mean_eta'] for r in rs]):5.2f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "fair_baselines_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
