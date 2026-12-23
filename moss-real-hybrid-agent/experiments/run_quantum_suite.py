"""
Quantum-layer suite: PQC policy optimisation with shot-cost accounting.

Settings: 3 qubits, 3 layers (P=18), 4-class phase discrimination, 64 shots,
ideal (p_noise=0) and noisy (p_noise=0.05), 180 steps, 5 seeds.
Methods: PG-Adam, oracle QNG (exact QFIM), QNA-TR (exact QFIM, companion method),
QNG with tomography-estimated QFIM (recomputed every step / amortised every 5).

Also measures tomography QFIM error vs shots per setting (for the cost figure).
Outputs results/quantum_results.json.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import quantum_layer as ql
import quantum_policy as qp

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

SETTINGS = {
    "ideal_shots64": dict(p_noise=0.0, shots=64, layers=3, steps=180),
    "noisy_shots64": dict(p_noise=0.05, shots=64, layers=3, steps=180),
}
SEEDS = [0, 1, 2, 3, 4]
METHODS = [
    ("PG-Adam", {}),
    ("QNG-exact", dict(lam_fixed=0.005)),
    ("QNA-TR", {}),
    ("QNG-estimated", dict(n_tomo=64, lam_fixed=0.05, recompute_every=1)),
    ("QNG-estimated", dict(n_tomo=64, lam_fixed=0.05, recompute_every=5)),
]
METHOD_LABELS = {
    "PG-Adam": "PG-Adam",
    "QNG-exact": "QNG exacto (oráculo)",
    "QNA-TR": "QNA-TR exacto",
    "QNG-est-1": "QNG estimado (cada paso)",
    "QNG-est-5": "QNG estimado (cada 5)",
}


def method_label(method, extra):
    if method == "QNG-estimated":
        return "QNG-est-1" if extra.get("recompute_every", 1) == 1 else "QNG-est-5"
    return method


def interp_at(shots, J, budget):
    shots = np.asarray(shots, dtype=float)
    J = np.asarray(J, dtype=float)
    if budget >= shots[-1]:
        return float(J[-1])
    return float(np.interp(budget, shots, J))


def main():
    t0 = time.time()
    out = {"settings": SETTINGS, "seeds": SEEDS, "runs": [], "tomography_error": [],
           "budgets": [25000, 60000, 200000, 500000]}
    for sc_name, sc in SETTINGS.items():
        for method, extra in METHODS:
            label = method_label(method, extra)
            for seed in SEEDS:
                r = ql.run_method(method, sc, seed, extra)
                r["setting"] = sc_name
                r["label"] = label
                out["runs"].append(r)
                print(f"{sc_name:14s} {label:16s} seed={seed} finalJ={r['final_J']:.4f} "
                      f"auc25={r['auc_25']:.4f} shots={r['shots_total']:.0f} "
                      f"t={r['elapsed_s']:.2f}s", flush=True)
        # tomography error vs n_tomo on a fixed noisy/ideal policy
        pol = qp.PQCPolicy(n=3, layers=sc["layers"], p_noise=sc["p_noise"])
        ctx = qp.make_contexts()
        for seed in [0, 1, 2]:
            theta = np.random.default_rng(1000 + seed).normal(0.0, 0.3, pol.n_params)
            F_ex = pol.evaluate(theta, ctx, qp.make_rewards())["Fq"]
            rng = np.random.default_rng(7000 + seed)
            for n_tomo in [16, 32, 64, 128, 256, 512, 1024]:
                F_est = ql.estimated_qfim(pol, theta, ctx, n_tomo, rng)
                rel = float(np.linalg.norm(F_est - F_ex) / np.linalg.norm(F_ex))
                out["tomography_error"].append({
                    "setting": sc_name, "seed": seed, "n_tomo": n_tomo,
                    "rel_error": rel, "shots": 27 * n_tomo * len(ctx)})
        print(f"  tomography errors done ({time.time()-t0:.1f}s)", flush=True)

    # summaries
    summary = {}
    for sc_name in SETTINGS:
        summary[sc_name] = {}
        for label in METHOD_LABELS.values():
            pass
        for label in ["PG-Adam", "QNG-exact", "QNA-TR", "QNG-est-1", "QNG-est-5"]:
            rs = [r for r in out["runs"] if r["setting"] == sc_name and r["label"] == label]
            if not rs:
                continue
            entry = {}
            for k in ("final_J", "auc_25", "J_at_25", "shots_total", "n_iters", "elapsed_s"):
                vals = np.array([r[k] for r in rs], dtype=float)
                entry[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
            entry["J_at_budget"] = {}
            for B in out["budgets"]:
                vals = np.array([interp_at(r["history"]["shots"], r["history"]["J"], B) for r in rs])
                entry["J_at_budget"][str(B)] = {"mean": float(vals.mean()),
                                                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
            summary[sc_name][label] = entry
    out["summary"] = summary
    out["wall_seconds"] = float(time.time() - t0)
    path = os.path.join(RESULTS, "quantum_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {path} ({time.time()-t0:.1f}s)")
    for sc_name in SETTINGS:
        print(f"\n== {sc_name}")
        for label, e in summary[sc_name].items():
            print(f"  {label:16s} finalJ {e['final_J']['mean']:.4f}±{e['final_J']['std']:.4f} "
                  f"auc25 {e['auc_25']['mean']:.4f} shots {e['shots_total']['mean']:.0f} "
                  f"iters {e['n_iters']['mean']:.1f} J@25k {e['J_at_budget']['25000']['mean']:.4f} "
                  f"J@200k {e['J_at_budget']['200000']['mean']:.4f}")


if __name__ == "__main__":
    main()
