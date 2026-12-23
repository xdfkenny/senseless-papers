"""
Extended experiment suite (v0.3): robustness and generalization scenarios.

Scenarios
---------
noise_sweep     : depolarizing probability p in {0, 0.02, 0.05, 0.08, 0.12}
depth_sweep     : circuit depth L in {2, 3, 5, 7}  (P = 12, 18, 30, 42)
low_shot_sweep  : shots per context S in {4, 8, 16, 64}
parity_task     : 2-local vs global parity action partition (K=4)
k8_task         : harder discrimination task with 8 contexts and 8 actions
reward_shift    : non-stationary environment; optimal action changes at step 80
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

QNA_CFG = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5,
               lam_min=0.005, lam_max=0.5, snr0=1.0, eta_max=1.0, backtrack=True)
QNG005_CFG = dict(lr=1.0, lam_fixed=0.05, adaptive=False, use_tr=False, backtrack=False)
QNG030_CFG = dict(lr=0.8, lam_fixed=0.3, adaptive=False, use_tr=False, backtrack=False)

METHODS = {
    "PG-Adam": ("pg_adam", dict(lr=0.03)),
    "QNG (lambda=0.05)": ("qng", QNG005_CFG),
    "QNG (lambda=0.30)": ("qng", QNG030_CFG),
    "QNA (proposed)": ("qnpg_adapt", QNA_CFG),
}
METHODS_ORDER = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]


def make_tasks():
    tasks = []
    # A. noise sweep
    for p_noise in [0.0, 0.02, 0.05, 0.08, 0.12]:
        for m in METHODS_ORDER:
            for seed in range(4):
                tasks.append(dict(scenario="noise_sweep", axis="p_noise", value=p_noise,
                                  method=m, seed=seed, p_noise=p_noise, shots=64,
                                  layers=3, steps=160, action_mapping="contiguous",
                                  task="k4"))
    # B. depth sweep
    for layers in [2, 3, 5, 7]:
        for m in METHODS_ORDER:
            for seed in range(4):
                tasks.append(dict(scenario="depth_sweep", axis="layers", value=layers,
                                  method=m, seed=seed, p_noise=0.05, shots=64,
                                  layers=layers, steps=160, action_mapping="contiguous",
                                  task="k4"))
    # C. low-shot sweep
    for shots in [4, 8, 16, 64]:
        for m in METHODS_ORDER:
            for seed in range(4):
                tasks.append(dict(scenario="low_shot_sweep", axis="shots", value=shots,
                                  method=m, seed=seed, p_noise=0.05, shots=shots,
                                  layers=3, steps=160, action_mapping="contiguous",
                                  task="k4"))
    # D. parity action partition
    for m in METHODS_ORDER:
        for seed in range(5):
            tasks.append(dict(scenario="parity_task", axis="task", value="parity",
                              method=m, seed=seed, p_noise=0.05, shots=64,
                              layers=3, steps=180, action_mapping="parity", task="k4"))
    # E. K=8 task
    for m in METHODS_ORDER:
        for seed in range(5):
            tasks.append(dict(scenario="k8_task", axis="task", value="k8",
                              method=m, seed=seed, p_noise=0.05, shots=64,
                              layers=3, steps=160, action_mapping="contiguous", task="k8"))
    # F. non-stationary reward shift
    for m in METHODS_ORDER:
        for seed in range(5):
            tasks.append(dict(scenario="reward_shift", axis="task", value="reward_shift",
                              method=m, seed=seed, p_noise=0.05, shots=64,
                              layers=3, steps=180, action_mapping="contiguous",
                              task="k4_shift", shift_step=80))
    return tasks


def run_one(task):
    task = dict(task)
    seed = task["seed"]
    layers = task["layers"]
    p_noise = task["p_noise"]
    shots = task["shots"]
    task_kind = task["task"]
    n_actions = 8 if task_kind == "k8" else 4
    policy = qp.PQCPolicy(n=3, layers=layers, p_noise=p_noise, n_actions=n_actions,
                          action_mapping=task["action_mapping"])
    if task_kind == "k8":
        contexts = qp.make_contexts_k8()
        rewards = qp.make_rewards_k8()
    else:
        contexts = qp.make_contexts()
        rewards = qp.make_rewards()
    theta0 = np.random.default_rng(3000 + seed).normal(0.0, 0.3, policy.n_params)
    # deterministic stream per scenario/seed (paired across methods within a task)
    scen_code = sum(ord(ch) for ch in task["scenario"])
    rng = np.random.default_rng(7000 + 41 * seed + 13 * scen_code + 17 * layers + 19 * shots +
                                int(round(100 * p_noise)))
    mkey, cfg = METHODS[task["method"]]
    reward_events = None
    if task_kind == "k4_shift":
        reward_events = {task["shift_step"]: qp.make_shifted_rewards()}
    t0 = time.time()
    theta, hist = train(policy, theta0, mkey, contexts, rewards, steps=task["steps"],
                        shots=shots, rng=rng, config=cfg, reward_events=reward_events)
    elapsed = time.time() - t0
    J = np.array(hist["J"])
    n = len(J)
    out = dict(task)
    out.update({
        "elapsed_s": elapsed,
        "final_J": float(J[-1]),
        "best_J": float(J.max()),
        "auc_25": float(np.trapezoid(J[:26], dx=1.0) / 25.0),
        "auc_50": float(np.trapezoid(J[:51], dx=1.0) / 50.0),
        "auc_100": float(np.trapezoid(J[:101], dx=1.0) / 100.0),
        "J_at_25": float(J[25]),
        "J_at_50": float(J[50]),
        "mean_eta": float(np.mean(hist["eta"][1:])) if len(hist["eta"]) > 1 else 1.0,
        "median_lam_first5": float(np.median(hist["lam"][:5])),
        "median_lam_last30": float(np.median(hist["lam"][-30:])),
        "median_cond": float(np.median(hist["cond"][:])) if np.any(np.array(hist["cond"]) > 0) else 0.0,
        "max_kl": float(np.max(hist["kl_step"])),
        "mean_kl_after20": float(np.mean(hist["kl_step"][20:])),
        "history": {k: [float(x) for x in v] for k, v in hist.items()},
    })
    if task_kind == "k4_shift":
        s = task["shift_step"]
        pre = J[s - 10:s]
        pre_level = float(np.mean(pre))
        post_initial = float(J[s])
        threshold = 0.9 * pre_level
        # first iteration >= s with J >= threshold
        rec = None
        for idx in range(s, n):
            if J[idx] >= threshold:
                rec = idx - s
                break
        out.update({
            "pre_shift_level": pre_level,
            "post_initial_J": post_initial,
            "recovery_threshold": float(threshold),
            "recovery_steps": -1 if rec is None else int(rec),
            "post_auc_50": float(np.mean(J[s:s + 50])),
            "final_J": float(J[-1]),
        })
    return out


def summarize(results):
    rows_by_scenario = {}
    scenarios = sorted({r["scenario"] for r in results})
    for sc in ["noise_sweep", "depth_sweep", "low_shot_sweep"]:
        axis = {"noise_sweep": "p_noise", "depth_sweep": "layers", "low_shot_sweep": "shots"}[sc]
        vals = sorted({r[axis] for r in results if r["scenario"] == sc})
        lines = [f"\n=== {sc} ==="]
        for v in vals:
            lines.append(f"-- {axis} = {v}")
            for m in METHODS_ORDER:
                rs = [r for r in results if r["scenario"] == sc and r[axis] == v and r["method"] == m]
                if not rs:
                    continue
                fj = np.array([r["final_J"] for r in rs]); au = np.array([r["auc_25"] for r in rs])
                lam_end = np.mean([r["median_lam_last30"] for r in rs])
                eta = np.mean([r["mean_eta"] for r in rs])
                lines.append(f"  {m:20s} final={fj.mean():.4f}+-{fj.std(ddof=1):.4f} "
                             f"auc25={au.mean():.4f}+-{au.std(ddof=1):.4f} "
                             f"lam_end={lam_end:.3f} eta={eta:.2f}")
        rows_by_scenario[sc] = lines
    for sc in ["parity_task", "k8_task", "reward_shift"]:
        lines = [f"\n=== {sc} ==="]
        for m in METHODS_ORDER:
            rs = [r for r in results if r["scenario"] == sc and r["method"] == m]
            if not rs:
                continue
            fj = np.array([r["final_J"] for r in rs]); au = np.array([r["auc_25"] for r in rs])
            line = f"  {m:20s} final={fj.mean():.4f}+-{fj.std(ddof=1):.4f} auc25={au.mean():.4f}+-{au.std(ddof=1):.4f}"
            if sc == "reward_shift":
                pre = np.mean([r["pre_shift_level"] for r in rs])
                post0 = np.mean([r["post_initial_J"] for r in rs])
                rec = [r["recovery_steps"] for r in rs if r["recovery_steps"] >= 0]
                post_auc = np.mean([r["post_auc_50"] for r in rs])
                line += (f" pre={pre:.4f} post0={post0:.4f} post_auc50={post_auc:.4f} "
                         f"rec_steps={np.mean(rec) if rec else float('nan'):.1f} "
                         f"({len(rec)}/{len(rs)} recovered)")
            lines.append(line)
        rows_by_scenario[sc] = lines
    return "\n".join("\n".join(v) for v in rows_by_scenario.values())


def main():
    tasks = make_tasks()
    print(f"Launching {len(tasks)} extended runs on {min(8, os.cpu_count() or 4)} workers...", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if i % 20 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} done ({time.time()-t0:.1f}s)", flush=True)
    order = {m: i for i, m in enumerate(METHODS_ORDER)}
    results.sort(key=lambda r: (r["scenario"], str(r["value"]), order.get(r["method"], 9), r["seed"]))
    with open(os.path.join(RESULTS, "extended_results.json"), "w") as f:
        json.dump({"methods": METHODS, "results": results}, f, indent=1)
    summary = summarize(results)
    print(summary)
    with open(os.path.join(RESULTS, "extended_summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
