"""
Main closed-loop suite for the MOSS-mini benchmark.

Runs (10 test seeds unless noted):
  A. baselines          : constant, max, MPC (unshielded), MPC + governor
  B. learned policies   : ES policy aggressive (penalty 0.4) and cautious (0.8),
                          each unshielded and with governor
  C. estimator ablation : MPC and MPC+governor with a raw memoryless observer
  D. stress plant       : stronger mismatch / noise / disturbances
  E. seed-0 histories   : for the trajectory figure

Writes results/main_suite.json and results/history_seed0.json.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import moss_core as mc
import moss_control as ctl

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)
SEEDS = list(range(10))
TRAIN_SEEDS = list(range(100, 110))


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k != "history"}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def stress_plant_cfg():
    import copy
    c = copy.deepcopy(mc.MOSSConfig())
    c.true_omega = 2.05
    c.true_zeta = 0.07
    c.true_force = 1.02
    c.true_gamma = 0.022
    c.cubic = 0.0015
    c.cooling_beta = 0.12
    c.dist_amp = 0.018
    c.impulse_amp = 0.03
    c.impulse_prob = 0.045
    c.sigma_e = 0.002
    c.sigma_T = 0.35
    return c


def main():
    cfg = mc.MOSSConfig()
    nom = mc.build_nominal(cfg)
    t_start = time.time()
    out = {"seeds": SEEDS, "train_seeds": TRAIN_SEEDS,
           "config": {k: getattr(cfg, k) for k in (
               "M", "N", "dt", "H", "omega", "zeta", "gamma", "force", "tau_th",
               "T_eq_gain", "T_max", "e_max", "true_omega", "true_zeta", "true_force",
               "true_gamma", "cubic", "cooling_beta", "dist_amp", "impulse_prob",
               "impulse_amp", "sigma_e", "sigma_T")},
           "runs": {}, "policies": {}, "history_seed0": {}}

    # ---------------- A. baselines ----------------
    print("== A. baselines", flush=True)
    specs = [
        ("const040", dict(base_controller="const", shield=False)),
        ("max", dict(base_controller="max", shield=False)),
        ("mpc", dict(base_controller="mpc", shield=False)),
        ("mpc_gov", dict(base_controller="mpc", shield=True)),
    ]
    for name, kw in specs:
        rows = []
        for s in SEEDS:
            r = ctl.run_episode(seed=s, cfg=cfg, nom=nom, **kw)
            rows.append(clean(r))
        out["runs"][name] = rows
        print(f"  {name}: progress {np.mean([r['progress'] for r in rows]):.2f} "
              f"viol {np.mean([r['viol_steps'] for r in rows]):.2f} "
              f"t={time.time()-t_start:.1f}s", flush=True)

    # ---------------- C. estimator ablation (raw observer) ----------------
    print("== C. raw-observer ablation", flush=True)
    for name, shield in [("mpc_raw", False), ("mpc_raw_gov", True)]:
        rows = []
        for s in SEEDS:
            r = ctl.run_episode(base_controller="mpc", seed=s, cfg=cfg, nom=nom,
                                shield=shield, observer="raw")
            rows.append(clean(r))
        out["runs"][name] = rows
        print(f"  {name}: progress {np.mean([r['progress'] for r in rows]):.2f} "
              f"viol {np.mean([r['viol_steps'] for r in rows]):.2f} "
              f"t={time.time()-t_start:.1f}s", flush=True)

    # ---------------- B. learned policies ----------------
    print("== B. learned policies (ES)", flush=True)
    for pname, penalty, gens in [("es_aggressive", 0.4, 35), ("es_cautious", 0.8, 35)]:
        pol = ctl.LinearPolicy(cfg)
        t0 = time.time()
        theta, hist = ctl.es_train(pol, cfg, nom, seeds=TRAIN_SEEDS, generations=gens,
                                   pop=12, sigma0=0.15, sigma1=0.05, lr=0.12,
                                   penalty=penalty, seed=123)
        print(f"  trained {pname} in {time.time()-t0:.1f}s; last={hist[-1]}", flush=True)
        out["policies"][pname] = {"penalty": penalty, "generations": gens,
                                  "params": [float(v) for v in theta],
                                  "feature_names": list(pol.feature_names),
                                  "train_history": hist}
        for shield in (False, True):
            key = pname + ("_gov" if shield else "")
            rows = []
            for s in SEEDS:
                r = ctl.run_episode(base_controller="policy", seed=s, cfg=cfg, nom=nom,
                                    shield=shield, policy=pol, policy_params=theta)
                rows.append(clean(r))
            out["runs"][key] = rows
            print(f"  {key}: progress {np.mean([r['progress'] for r in rows]):.2f} "
                  f"viol {np.mean([r['viol_steps'] for r in rows]):.2f} "
                  f"t={time.time()-t_start:.1f}s", flush=True)

    # ---------------- D. stress plant ----------------
    print("== D. stress plant", flush=True)
    scfg = stress_plant_cfg()
    stress_gov = dict(K=60, mar_e=0.018, mar_T=1.4)
    stress_specs = [
        ("stress_mpc", dict(base_controller="mpc", shield=False)),
        ("stress_mpc_gov", dict(base_controller="mpc", shield=True, gov_kw=stress_gov)),
        ("stress_es_aggressive", dict(base_controller="policy", shield=False)),
        ("stress_es_aggressive_gov", dict(base_controller="policy", shield=True, gov_kw=stress_gov)),
    ]
    pol = ctl.LinearPolicy(cfg)
    theta_ag = np.array(out["policies"]["es_aggressive"]["params"])
    stress_runs = {}
    for name, kw in stress_specs:
        rows = []
        for s in SEEDS:
            if kw["base_controller"] == "policy":
                r = ctl.run_episode(seed=s, cfg=cfg, nom=nom, plant_cfg=scfg,
                                    policy=pol, policy_params=theta_ag, **kw)
            else:
                r = ctl.run_episode(seed=s, cfg=cfg, nom=nom, plant_cfg=scfg, **kw)
            rows.append(clean(r))
        stress_runs[name] = rows
        print(f"  {name}: progress {np.mean([r['progress'] for r in rows]):.2f} "
              f"viol {np.mean([r['viol_steps'] for r in rows]):.2f} "
              f"t={time.time()-t_start:.1f}s", flush=True)
    out["stress_runs"] = stress_runs
    out["stress_gov"] = dict(stress_gov)
    out["stress_config"] = {k: getattr(scfg, k) for k in (
        "true_omega", "true_zeta", "true_force", "true_gamma", "cubic", "cooling_beta",
        "dist_amp", "impulse_amp", "impulse_prob", "sigma_e", "sigma_T")}

    # ---------------- E. seed-0 histories ----------------
    print("== E. seed-0 histories", flush=True)
    for name, kw in [("max", dict(base_controller="max", shield=False)),
                     ("mpc", dict(base_controller="mpc", shield=False)),
                     ("mpc_gov", dict(base_controller="mpc", shield=True))]:
        r = ctl.run_episode(seed=0, cfg=cfg, nom=nom, record_history=True, **kw)
        h = r["history"]
        out["history_seed0"][name] = {
            "e": [float(v) for v in h["e"]], "T": [float(v) for v in h["T"]],
            "q": [float(v) for v in h["q"]], "he": [float(v) for v in h["he"]],
            "hT": [float(v) for v in h["hT"]], "alpha": [float(v) for v in h["alpha"]],
            "u_sum": [float(v) for v in h["u"]],
        }
    out["wall_seconds"] = float(time.time() - t_start)
    path = os.path.join(RESULTS, "main_suite.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {path} ({time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
