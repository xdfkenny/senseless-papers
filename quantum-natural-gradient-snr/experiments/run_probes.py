"""Follow-up probes for two reviewer points: L=2 landscape and K=8 Helstrom gap."""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quantum_policy as qp
from optimizers import train

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
QNA_V2 = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5, lam_min=0.005,
              lam_max=0.05, snr0=0.5, snr_mode="debiased", eta_max=1.0, backtrack=True)
QNA_LEGACY = dict(kappa=0.0, adaptive=True, use_tr=True, eps_tr=0.2, delta_fs=0.5, lam_min=0.005,
                  lam_max=0.5, snr0=1.0, snr_mode="ratio", eta_max=1.0, backtrack=True)
QNG005 = dict(lr=1.0, lam_fixed=0.005, adaptive=False, use_tr=False, backtrack=False)


def l2_probe(task):
    label, method, cfg, steps, seed = task["label"], task["method"], task["cfg"], task["steps"], task["seed"]
    pol = qp.PQCPolicy(3, 2, 0.05)
    ctx, R = qp.make_contexts(), qp.make_rewards()
    theta0 = np.random.default_rng(3000 if task.get("matched_seed", True) else 9000 + seed).normal(0.0, 0.3, pol.n_params)
    rng = np.random.default_rng(7000 + 13 * sum(ord(c) for c in "depth_sweep") + 17 * 2 + 19 * 64 + 5) if task.get("matched_seed", True) \
        else np.random.default_rng(100 + seed)
    _, h = train(pol, theta0, method, ctx, R, steps=steps, shots=64, rng=rng, config=cfg)
    J = np.array(h["J"])
    return dict(kind="l2", label=label, seed=seed, final_J=float(J[-1]), best_J=float(J.max()))


def k8_probe(task):
    label, method, cfg, steps, seed = task["label"], task["method"], task["cfg"], task["steps"], task["seed"]
    L = task["L"]
    pol = qp.PQCPolicy(3, L, 0.05, n_actions=8)
    ctx, R = qp.make_contexts_k8(), qp.make_rewards_k8()
    theta0 = np.random.default_rng(3000 + seed).normal(0.0, 0.3, pol.n_params)
    rng = np.random.default_rng(7000 + 41 * seed + 13 * sum(ord(c) for c in "k8_task") + 17 * L + 19 * 64 + 5)
    _, h = train(pol, theta0, method, ctx, R, steps=steps, shots=64, rng=rng, config=cfg)
    J = np.array(h["J"])
    return dict(kind="k8", label=label, L=L, seed=seed, final_J=float(J[-1]), best_J=float(J.max()),
                J_at_160=float(J[160]) if len(J) > 160 else None)


def main():
    tasks = []
    # L=2 matched-seed probes
    tasks.append(("l2", dict(label="L2 PG-Adam 800 (seed0)", method="pg_adam", cfg=dict(lr=0.03), steps=800, seed=0)))
    tasks.append(("l2", dict(label="L2 QNG .005 500 (seed0)", method="qng", cfg=QNG005, steps=500, seed=0)))
    tasks.append(("l2", dict(label="L2 QNA legacy 500 (seed0)", method="qnpg_adapt", cfg=QNA_LEGACY, steps=500, seed=0)))
    for s in range(8):
        tasks.append(("l2", dict(label="L2 PG-Adam 300 restart", method="pg_adam", cfg=dict(lr=0.03), steps=300, seed=s, matched_seed=False)))
    # K=8 longer probes
    for L in [3, 5]:
        for m, method, cfg in [("PG-Adam", "pg_adam", dict(lr=0.03)), ("QNG .005", "qng", QNG005), ("QNA-v2", "qnpg_adapt", QNA_V2)]:
            tasks.append(("k8", dict(label=f"K8 L{L} {m} 600 (seed0)", method=method, cfg=cfg, steps=600, seed=0, L=L)))
    print(f"Launching {len(tasks)} probes...", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(l2_probe if k == "l2" else k8_probe, t) for k, t in tasks]
        for f in as_completed(futs):
            out.append(f.result())
    out.sort(key=lambda r: (r["kind"], r["label"], r["seed"]))
    json.dump(out, open(os.path.join(RES, "probes_results.json"), "w"), indent=1)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
