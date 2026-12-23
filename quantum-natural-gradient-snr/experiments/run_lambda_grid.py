"""
Dense fixed-damping grid for QNG with fair learning rate eta=1 (reviewer v0.4).

Scenarios include the four core settings (identical initialisations and shot
streams to run_experiments.py so that lambda=0.05 reproduces the published
anchor), the stress setting, and five extended settings highlighted in review:
parity partition, S=4, p=0.12, L=7 and L=2.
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
LAMBDAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def make_scenarios():
    sc = {}
    core_defs = {
        "ideal_exact": dict(p=0.0, shots=None, layers=3),
        "noisy_exact": dict(p=0.05, shots=None, layers=3),
        "ideal_shots64": dict(p=0.0, shots=64, layers=3),
        "noisy_shots64": dict(p=0.05, shots=64, layers=3),
    }
    for name, d in core_defs.items():
        sc[name] = dict(group="core", rng_mode="core", rng_key=name, seeds=5, steps=180,
                        action_mapping="contiguous", task="k4", **d)
    ext_defs = {
        "parity_task": dict(p=0.05, shots=64, layers=3, seeds=5, steps=180,
                            action_mapping="parity", task="parity_task"),
        "low_shot_s4": dict(p=0.05, shots=4, layers=3, seeds=4, steps=160,
                            action_mapping="contiguous", task="low_shot_sweep"),
        "noise_p012": dict(p=0.12, shots=64, layers=3, seeds=4, steps=160,
                           action_mapping="contiguous", task="noise_sweep"),
        "depth_l7": dict(p=0.05, shots=64, layers=7, seeds=4, steps=160,
                         action_mapping="contiguous", task="depth_sweep"),
        "depth_l2": dict(p=0.05, shots=64, layers=2, seeds=4, steps=160,
                         action_mapping="contiguous", task="depth_sweep"),
    }
    for name, d in ext_defs.items():
        sc[name] = dict(group="extended", rng_mode="extended", rng_key=d["task"], **d)
    sc["stress_l5_p008"] = dict(group="stress", rng_mode="stress", rng_key="deep_noisy_shots64",
                                 p=0.08, shots=64, layers=5, seeds=3, steps=150,
                                 action_mapping="contiguous", task="k4")
    return sc


SCENARIOS = make_scenarios()


def run_one(task):
    name = task["scenario"]
    lam = task["lam"]
    seed = task["seed"]
    d = SCENARIOS[name]
    pol = qp.PQCPolicy(n=3, layers=d["layers"], p_noise=d["p"], action_mapping=d["action_mapping"],
                       n_actions=4)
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
    cfg = dict(lr=1.0, lam_fixed=lam, adaptive=False, use_tr=False, backtrack=False)
    t0 = time.time()
    theta, hist = train(pol, theta0, "qng", ctx, R, steps=d["steps"], shots=d["shots"], rng=rng, config=cfg)
    J = np.array(hist["J"])
    return dict(scenario=name, group=d["group"], lam=lam, seed=seed, final_J=float(J[-1]),
                best_J=float(J.max()), auc_25=float(np.trapezoid(J[:26], dx=1.0) / 25.0),
                auc_50=float(np.trapezoid(J[:51], dx=1.0) / 50.0),
                auc_100=float(np.trapezoid(J[:101], dx=1.0) / 100.0),
                J_at_25=float(J[25]), J_at_50=float(J[50]),
                median_lam_last30=float(np.median(hist["lam"][-30:])),
                mean_eta=float(np.mean(hist["eta"][1:])), max_kl=float(np.max(hist["kl_step"])),
                elapsed_s=time.time() - t0,
                J_history=[float(x) for x in J])


def main():
    tasks = []
    for name, d in SCENARIOS.items():
        for lam in LAMBDAS:
            for seed in range(d["seeds"]):
                tasks.append(dict(scenario=name, lam=lam, seed=seed))
    print(f"Launching {len(tasks)} fixed-lambda grid runs...", flush=True)
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if i % 40 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} ({time.time()-t0:.1f}s)", flush=True)
    res.sort(key=lambda r: (r["scenario"], r["lam"], r["seed"]))
    with open(os.path.join(RESULTS, "lambda_grid_results.json"), "w") as f:
        json.dump({"lambdas": LAMBDAS, "results": res}, f, indent=1)

    lines = ["Fixed-lambda grid (eta=1 for all; mean over seeds)"]
    for name, d in SCENARIOS.items():
        lines.append(f"\n=== {name} (seeds={d['seeds']}, steps={d['steps']}, p={d['p']}, S={d['shots']}, L={d['layers']}) ===")
        lines.append(f"{'lambda':>7s} {'AUC25':>8s} {'Jfinal':>8s} {'J@25':>8s} {'J@50':>8s}")
        best_auc = (-1, None); best_fin = (-1, None)
        for lam in LAMBDAS:
            rs = [r for r in res if r["scenario"] == name and r["lam"] == lam]
            au = np.mean([r["auc_25"] for r in rs]); fj = np.mean([r["final_J"] for r in rs])
            j25 = np.mean([r["J_at_25"] for r in rs]); j50 = np.mean([r["J_at_50"] for r in rs])
            lines.append(f"{lam:7.3f} {au:8.4f} {fj:8.4f} {j25:8.4f} {j50:8.4f}")
            if au > best_auc[0]: best_auc = (au, lam)
            if fj > best_fin[0]: best_fin = (fj, lam)
        lines.append(f"  best fixed lambda by AUC25: {best_auc[1]} ({best_auc[0]:.4f}); by Jfinal: {best_fin[1]} ({best_fin[0]:.4f})")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "lambda_grid_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
