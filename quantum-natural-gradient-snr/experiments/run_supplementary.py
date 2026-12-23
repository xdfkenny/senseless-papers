"""Supplementary experiments: finite-shot precision sweep and kappa ablation."""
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

BASE_QNA = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5,
                lam_min=0.005, lam_max=0.5, snr0=1.0, eta_max=1.0, backtrack=True)

METHODS = {
    "PG-Adam": ("pg_adam", dict(lr=0.03)),
    "QNG (lambda=0.05)": ("qng", dict(lr=1.0, lam_fixed=0.05, adaptive=False,
                                      use_tr=False, backtrack=False)),
    "QNG (lambda=0.30)": ("qng", dict(lr=0.8, lam_fixed=0.3, adaptive=False,
                                      use_tr=False, backtrack=False)),
    "QNA (proposed)": ("qnpg_adapt", BASE_QNA),
    "QNA kappa=0.5": ("qnpg_adapt", dict(BASE_QNA, kappa=0.5)),
}


def run_one(task):
    exp, tag, shots, seed, method, steps = task
    pol = qp.PQCPolicy(n=3, layers=3, p_noise=0.05)
    contexts, rewards = qp.make_contexts(), qp.make_rewards()
    theta0 = np.random.default_rng(1000 + seed).normal(0.0, 0.3, pol.n_params)
    rng = np.random.default_rng(5000 + 11 * seed + 13 * shots + (0 if "kappa" not in method else 99))
    mk, cfg = METHODS[method]
    _, hist = train(pol, theta0, mk, contexts, rewards, steps=steps,
                    shots=(None if shots == 0 else shots), rng=rng, config=cfg)
    J = np.array(hist["J"])
    return {
        "exp": exp, "tag": tag, "shots": shots, "seed": seed, "method": method,
        "final_J": float(J[-1]), "auc_25": float(np.trapezoid(J[:26]) / 25.0),
        "auc_50": float(np.trapezoid(J[:51]) / 50.0),
        "J_at_25": float(J[25]), "J_at_50": float(J[50]),
        "history": {k: [float(x) for x in v] for k, v in hist.items()},
    }


def main():
    tasks = []
    # precision / shot sweep
    for shots in [16, 64, 256, 0]:  # 0 = exact gradient reference
        for method in ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]:
            for seed in range(5):
                tasks.append(("shot_sweep", f"shots={shots}", shots, seed, method, 180))
    # kappa ablation at 64 shots
    for method in ["QNA kappa=0.5"]:
        for seed in range(5):
            tasks.append(("kappa_ablation", "shots=64", 64, seed, method, 180))
    # duplicate kappa=0 baseline with matching rng stream (shots=64 already in sweep, but
    # separate stream for the ablation tag)
    for seed in range(5):
        tasks.append(("kappa_ablation", "shots=64", 64, seed, "QNA (proposed)", 180))

    print(f"Launching {len(tasks)} supplementary runs...", flush=True)
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if i % 20 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} ({time.time()-t0:.1f}s)", flush=True)
    res.sort(key=lambda r: (r["exp"], r["tag"], r["method"], r["seed"]))
    with open(os.path.join(RESULTS, "supplementary_results.json"), "w") as f:
        json.dump(res, f, indent=1)

    lines = []
    for exp in ["shot_sweep", "kappa_ablation"]:
        lines.append(f"\n=== {exp} ===")
        tags = sorted({r["tag"] for r in res if r["exp"] == exp})
        for tag in tags:
            lines.append(f"-- {tag}")
            methods = sorted({r["method"] for r in res if r["exp"] == exp and r["tag"] == tag})
            for m in methods:
                rs = [r for r in res if r["exp"] == exp and r["tag"] == tag and r["method"] == m]
                vals = np.array([r["final_J"] for r in rs])
                auc = np.array([r["auc_25"] for r in rs])
                lines.append(f"  {m:20s} final={vals.mean():.4f}+-{vals.std(ddof=1):.4f} "
                             f"auc25={auc.mean():.4f}+-{auc.std(ddof=1):.4f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "supplementary_summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
