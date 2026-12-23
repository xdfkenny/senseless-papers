"""Paired seed-level analysis (bootstrap 95% CIs) of the 10-seed validation."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
R = json.load(open(os.path.join(RES, "validation_10seeds_results.json")))["results"]
SCEN = ["ideal_shots64", "noisy_shots64", "noisy_exact", "parity_task", "low_shot_s4"]
METHODS = ["PG-Adam", "QNG lam=0.001", "QNG lam=0.005", "QNG lam=0.02", "QNG lam=0.05",
           "CFIM lam=0.20", "QNA-TR legacy", "QNA-v2 debiased"]
REF = "QNG lam=0.005"
rng = np.random.default_rng(2026)


def vals(sc, m, key):
    return np.array([r[key] for r in sorted([r for r in R if r["scenario"] == sc and r["method"] == m], key=lambda r: r["seed"])])


def boot_ci(diff, n=20000):
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


lines = [f"Paired differences vs {REF} (10 seeds; mean [95% bootstrap CI]; + means method better)"]
for sc in SCEN:
    lines.append(f"\n=== {sc} ===")
    for key in ["auc_25", "final_J"]:
        ref = vals(sc, REF, key)
        lines.append(f"  {key}: {REF} mean={ref.mean():.4f}")
        for m in METHODS:
            if m == REF:
                continue
            v = vals(sc, m, key)
            assert len(v) == len(ref)
            d = v - ref
            lo, hi = boot_ci(d)
            lines.append(f"    {m:20s} diff={d.mean():+.4f} [{lo:+.4f},{hi:+.4f}] seeds_better={int(np.sum(d>0))}/10")
txt = "\n".join(lines)
print(txt)
open(os.path.join(RES, "validation_10seeds_paired.txt"), "w").write(txt + "\n")
