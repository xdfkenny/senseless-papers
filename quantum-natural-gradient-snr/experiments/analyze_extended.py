"""Derived analysis of the extended experiment suite for the manuscript."""
from __future__ import annotations

import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ext = json.load(open(os.path.join(RES, "extended_results.json")))["results"]
raw = json.load(open(os.path.join(RES, "raw_results.json")))["results"]
methods = ["PG-Adam", "QNG (lambda=0.05)", "QNG (lambda=0.30)", "QNA (proposed)"]


def ms(vals):
    vals = np.array(vals, dtype=float)
    return f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}"


def arr(sc, **conds):
    out = [r for r in ext if r["scenario"] == sc and all(r.get(k) == v for k, v in conds.items())]
    return out


print("=== NOISE SWEEP ===")
for p in [0.0, 0.02, 0.05, 0.08, 0.12]:
    print(f"p={p:.2f}")
    for m in methods:
        rs = arr("noise_sweep", p_noise=p, method=m)
        print(f"  {m:20s} J={ms([r['final_J'] for r in rs])}  AUC25={ms([r['auc_25'] for r in rs])}  "
              f"lam_end={np.mean([r['median_lam_last30'] for r in rs]):.3f}")

print("\n=== DEPTH SWEEP ===")
for L in [2, 3, 5, 7]:
    print(f"L={L}")
    for m in methods:
        rs = arr("depth_sweep", layers=L, method=m)
        print(f"  {m:20s} J={ms([r['final_J'] for r in rs])}  AUC25={ms([r['auc_25'] for r in rs])}  "
              f"cond_med={np.mean([r['median_cond'] for r in rs]):.1f}")

print("\n=== LOW-SHOT SWEEP ===")
for S in [4, 8, 16, 64]:
    print(f"S={S}")
    for m in methods:
        rs = arr("low_shot_sweep", shots=S, method=m)
        print(f"  {m:20s} J={ms([r['final_J'] for r in rs])}  AUC25={ms([r['auc_25'] for r in rs])}  "
              f"lam_first={np.mean([r['median_lam_first5'] for r in rs]):.3f} "
              f"lam_end={np.mean([r['median_lam_last30'] for r in rs]):.3f} "
              f"eta={np.mean([r['mean_eta'] for r in rs]):.2f}")

print("\n=== PARITY (vs contiguous main) ===")
for m in methods:
    rs = arr("parity_task", method=m)
    main = [r for r in raw if r["setting"] == "noisy_shots64" and r["method"] == m]
    print(f"  {m:20s} parity J={ms([r['final_J'] for r in rs])} AUC25={ms([r['auc_25'] for r in rs])} | "
          f"contig(main) J={ms([r['summaries']['final_J'] for r in main])} "
          f"AUC25={ms([r['summaries']['auc_25'] for r in main])}")

print("\n=== K=8 TASK ===")
for m in methods:
    rs = arr("k8_task", method=m)
    print(f"  {m:20s} J={ms([r['final_J'] for r in rs])} AUC25={ms([r['auc_25'] for r in rs])} "
          f"best={ms([r['best_J'] for r in rs])}")

print("\n=== REWARD SHIFT ===")
for m in methods:
    rs = arr("reward_shift", method=m)
    rec = [r["recovery_steps"] for r in rs if r["recovery_steps"] >= 0]
    # lambda and SNR around the shift
    lam_pre, lam_post, lam_end, snr_pre, snr_post = [], [], [], [], []
    for r in rs:
        lam = np.array(r["history"]["lam"]); snr = np.array(r["history"]["snr"])
        lam_pre.append(np.median(lam[65:80]))
        lam_post.append(np.median(lam[80:86]))
        lam_end.append(np.median(lam[-20:]))
        snr_pre.append(np.median(snr[65:80]))
        snr_post.append(np.median(snr[80:86]))
    print(f"  {m:20s} pre={ms([r['pre_shift_level'] for r in rs])} post0={ms([r['post_initial_J'] for r in rs])} "
          f"final={ms([r['final_J'] for r in rs])} postAUC50={ms([r['post_auc_50'] for r in rs])}")
    print(f"      recovery={rec} (mean {np.mean(rec) if rec else float('nan'):.1f}, {len(rec)}/{len(rs)}) | "
          f"lam pre/post/end={np.mean(lam_pre):.3f}/{np.mean(lam_post):.3f}/{np.mean(lam_end):.3f} | "
          f"snr pre/post={np.mean(snr_pre):.2f}/{np.mean(snr_post):.2f}")
    # J at selected steps after shift
    J = np.array([r["history"]["J"] for r in rs])
    print("      J at 79,80,85,90,100,120,150,180:", [round(float(J[:, i].mean()), 4) for i in [79, 80, 85, 90, 100, 120, 150, 180]])

print("\n=== LAMBDA / KL DIAGNOSTICS PER SCENARIO (QNA) ===")
for sc, axis, vals in [("noise_sweep", "p_noise", [0.0, 0.02, 0.05, 0.08, 0.12]),
                        ("depth_sweep", "layers", [2, 3, 5, 7]),
                        ("low_shot_sweep", "shots", [4, 8, 16, 64])]:
    for v in vals:
        rs = arr(sc, **{axis: v}, method="QNA (proposed)")
        print(f"  {sc} {axis}={v}: J={ms([r['final_J'] for r in rs])} lam_first={np.mean([r['median_lam_first5'] for r in rs]):.3f} "
              f"lam_end={np.mean([r['median_lam_last30'] for r in rs]):.3f} eta={np.mean([r['mean_eta'] for r in rs]):.2f} "
              f"maxKL={np.mean([r['max_kl'] for r in rs]):.4f}")
