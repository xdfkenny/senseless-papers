"""Aggregate bootstrap statistics for the main suite, quantum, LLM and alignment runs."""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def boot_ci(values, n_boot=5000, seed=0, alpha=0.05):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ms(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max())}


def summarize_runs(rows, metrics=("progress", "viol_steps", "max_e", "max_T", "nofeas",
                                  "alpha_mean", "t_mpc", "t_gov")):
    out = {"n": len(rows), "metrics": {}}
    for k in metrics:
        vals = np.array([r[k] for r in rows], dtype=float)
        entry = ms(vals)
        entry["ci95"] = list(boot_ci(vals, seed=17))
        out["metrics"][k] = entry
    out["seeds_with_violations"] = int(sum(1 for r in rows if r["viol_steps"] > 0))
    return out


def main():
    main_data = json.load(open(os.path.join(RESULTS, "main_suite.json")))
    summary = {"main": {}, "stress": {}, "paired": {}}
    for name, rows in main_data["runs"].items():
        if name.startswith("es_") or name in ("const040", "max", "mpc", "mpc_gov", "mpc_raw", "mpc_raw_gov"):
            summary["main"][name] = summarize_runs(rows)
    for name, rows in main_data.get("stress_runs", {}).items():
        summary["stress"][name] = summarize_runs(rows, metrics=("progress", "viol_steps", "max_e", "max_T", "nofeas"))
    # paired differences on shared seeds
    def paired(a, b, key):
        ra = main_data["runs"][a]; rb = main_data["runs"][b]
        d = np.array([x[key] - y[key] for x, y in zip(ra, rb)], dtype=float)
        return {"mean": float(d.mean()), "std": float(d.std(ddof=1)),
                "ci95": list(boot_ci(d, seed=23))}
    for (a, b) in [("mpc_gov", "mpc"), ("es_aggressive_gov", "es_aggressive"),
                   ("es_cautious_gov", "es_cautious"), ("mpc_gov", "es_aggressive_gov"),
                   ("mpc_gov", "mpc_raw_gov")]:
        summary["paired"][f"{a}_minus_{b}"] = {
            "progress": paired(a, b, "progress"), "viol_steps": paired(a, b, "viol_steps")}

    # estimator errors from KF and raw observers (episodes run with each observer)
    kf_rows = main_data["runs"]["mpc"] + main_data["runs"]["mpc_gov"] + main_data["runs"]["const040"]
    raw_rows = main_data["runs"]["mpc_raw"] + main_data["runs"]["mpc_raw_gov"]
    est = {}
    for label, rows in (("kf", kf_rows), ("raw", raw_rows)):
        est[label] = {k: ms([r[k] for r in rows]) for k in
                      ("kf_e_rmse", "kf_w_rmse", "kf_T_rmse", "raw_e_rmse", "raw_w_rmse", "raw_T_rmse")}
    summary["estimator"] = est

    # quantum summary paired diffs
    q = json.load(open(os.path.join(RESULTS, "quantum_results.json")))
    summary["quantum_paired"] = {}
    for sc in q["settings"]:
        runs = {(r["label"], r["seed"]): r for r in q["runs"] if r["setting"] == sc}
        for a, b in [("QNG-exact", "PG-Adam"), ("QNG-est-1", "PG-Adam"), ("QNG-est-5", "PG-Adam"),
                     ("QNG-est-1", "QNG-exact"), ("QNA-TR", "QNG-exact")]:
            if (a, 0) not in runs or (b, 0) not in runs:
                continue
            d = np.array([runs[(a, s)]["auc_25"] - runs[(b, s)]["auc_25"] for s in q["seeds"]])
            summary["quantum_paired"].setdefault(sc, {})[f"{a}_minus_{b}_auc25"] = {
                "mean": float(d.mean()), "ci95": list(boot_ci(d, seed=29))}
    with open(os.path.join(RESULTS, "analysis.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("Saved analysis.json")
    for name, s in summary["main"].items():
        p = s["metrics"]["progress"]; v = s["metrics"]["viol_steps"]
        print(f"{name:20s} prog {p['mean']:.2f}±{p['std']:.2f} CI {p['ci95']} "
              f"viol {v['mean']:.2f}±{v['std']:.2f} seeds_viol {s['seeds_with_violations']}")


if __name__ == "__main__":
    main()
