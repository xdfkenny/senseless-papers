"""
Final experiment runner for the paper draft.

Runs the quantum phase-discrimination bandit benchmark across optimisation
methods and regimes, in parallel, and stores raw histories + summary tables in
experiments/results/.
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
os.makedirs(RESULTS, exist_ok=True)

QNA_CFG = dict(
    kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5,
    lam_min=0.005, lam_max=0.5, snr0=1.0, eta_max=1.0, backtrack=True,
)
QNA_KAPPA_CFG = dict(QNA_CFG, kappa=0.5)
QNA_NOTR_CFG = dict(QNA_CFG, use_tr=False, backtrack=False)
QNG005_CFG = dict(lr=1.0, lam_fixed=0.05, adaptive=False, use_tr=False,
                  backtrack=False)
QNG030_CFG = dict(lr=0.8, lam_fixed=0.3, adaptive=False, use_tr=False,
                  backtrack=False)

METHODS = {
    "PG-SGD": ("pg_sgd", dict(lr=0.3)),
    "PG-Adam": ("pg_adam", dict(lr=0.03)),
    "QNG (lambda=0.05)": ("qng", QNG005_CFG),
    "QNG (lambda=0.30)": ("qng", QNG030_CFG),
    "QNA (proposed)": ("qnpg_adapt", QNA_CFG),
    "QNA w/o TR": ("qnpg_adapt", QNA_NOTR_CFG),
}

# name -> (p_noise, shots, layers, seeds, steps, methods_subset or None)
SETTINGS = {
    "ideal_exact": dict(p_noise=0.0, shots=None, layers=3, seeds=5, steps=180),
    "noisy_exact": dict(p_noise=0.05, shots=None, layers=3, seeds=5, steps=180),
    "ideal_shots64": dict(p_noise=0.0, shots=64, layers=3, seeds=5, steps=180),
    "noisy_shots64": dict(p_noise=0.05, shots=64, layers=3, seeds=5, steps=180),
    "deep_noisy_shots64": dict(p_noise=0.08, shots=64, layers=5, seeds=3, steps=150,
                               methods=["PG-Adam", "QNG (lambda=0.05)",
                                        "QNG (lambda=0.30)", "QNA (proposed)"]),
}


def run_one(task):
    setting, sconf, method, seed = task
    p_noise = sconf["p_noise"]
    shots = sconf["shots"]
    layers = sconf["layers"]
    pol = qp.PQCPolicy(n=3, layers=layers, p_noise=p_noise)
    contexts = qp.make_contexts()
    rewards = qp.make_rewards()
    init_rng = np.random.default_rng(1000 + seed)
    theta0 = init_rng.normal(0.0, 0.3, pol.n_params)
    method_key, cfg = METHODS[method]
    rng = np.random.default_rng(2000 + 37 * seed + 7 * len(setting))
    t0 = time.time()
    theta, hist = train(pol, theta0, method_key, contexts, rewards,
                        steps=sconf["steps"], shots=shots, rng=rng, config=cfg)
    elapsed = time.time() - t0
    J = np.array(hist["J"])
    steps_arr = np.arange(len(J))
    # cumulative area under learning curve for several windows
    summaries = {
        "final_J": float(J[-1]),
        "best_J": float(J.max()),
        "J_at_25": float(J[min(25, len(J) - 1)]),
        "J_at_50": float(J[min(50, len(J) - 1)]),
        "auc_25": float(np.trapezoid(J[:26], dx=1.0) / 25.0),
        "auc_50": float(np.trapezoid(J[:51], dx=1.0) / 50.0),
        "auc_100": float(np.trapezoid(J[:101], dx=1.0) / 100.0),
        "mean_lam": float(np.mean(hist["lam"])),
        "median_lam": float(np.median(hist["lam"])),
        "mean_eta": float(np.mean(hist["eta"][1:])) if len(hist["eta"]) > 1 else 1.0,
        "max_kl": float(np.max(hist["kl_step"])),
        "max_bures": float(np.max(hist["bures_step"])),
        "mean_kl_after20": float(np.mean(hist["kl_step"][20:])),
    }
    return {
        "setting": setting, "method": method, "seed": seed,
        "config": cfg, "steps": sconf["steps"], "p_noise": p_noise,
        "shots": shots, "layers": layers,
        "final_J": summaries["final_J"], "summaries": summaries,
        "history": {k: [float(x) for x in v] for k, v in hist.items()},
        "elapsed_s": elapsed,
    }


def main():
    tasks = []
    for setting, sconf in SETTINGS.items():
        for method in sconf.get("methods", list(METHODS.keys())):
            for seed in range(sconf["seeds"]):
                tasks.append((setting, sconf, method, seed))
    print(f"Launching {len(tasks)} runs on {os.cpu_count()} CPUs...", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 15 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} done ({time.time()-t0:.1f}s)", flush=True)
    results.sort(key=lambda r: (r["setting"], r["method"], r["seed"]))
    out_path = os.path.join(RESULTS, "raw_results.json")
    with open(out_path, "w") as f:
        json.dump({"settings": SETTINGS, "methods": METHODS, "results": results},
                  f, indent=1)
    print("Saved", out_path)

    # Summary table
    lines = []
    for setting in SETTINGS:
        lines.append(f"\n=== {setting} ===")
        methods = SETTINGS[setting].get("methods", list(METHODS.keys()))
        lines.append(f"{'method':20s} {'final_J':>14s} {'auc_25':>14s} "
                     f"{'auc_50':>14s} {'auc_100':>14s} {'J@25':>12s} {'J@50':>12s}")
        for method in methods:
            rs = [r for r in results if r["setting"] == setting and r["method"] == method]
            def ms(key):
                vals = np.array([r["summaries"][key] for r in rs])
                return f"{vals.mean():.4f}+-{vals.std(ddof=1) if len(vals)>1 else 0:.4f}"
            lines.append(f"{method:20s} {ms('final_J'):>14s} {ms('auc_25'):>14s} "
                         f"{ms('auc_50'):>14s} {ms('auc_100'):>14s} "
                         f"{ms('J_at_25'):>12s} {ms('J_at_50'):>12s}")
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(RESULTS, "summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
