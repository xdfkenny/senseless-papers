"""Synthetic validation of the two-half SNR estimators used by QNA-TR.

We draw two independent noisy gradients g1, g2 ~ N(g, sig^2 I_P) with known
true SNR = ||g|| / sqrt(P sig^2), and compare:
  * ratio     : ||(g1+g2)/2|| / sqrt( (1/4)||g1-g2||^2 )        (legacy, eq. 13)
  * debiased  : sqrt( max(g1 . g2, 0) / ( (1/4)||g1-g2||^2 ) )  (new)
"""
import os, sys
import numpy as np

rng = np.random.default_rng(2026)
P = 18
sig = 0.2            # per-coordinate std of each half-gradient
trials = 20000
print(f"Synthetic check: P={P}, half-noise sigma={sig}, trials={trials}")
print(f"{'true SNR':>8s} | {'old mean':>8s} {'old med':>8s} {'old 5-95':>15s} | {'deb mean':>8s} {'deb med':>8s} {'deb 5-95':>15s}")
rows = []
for true_snr in [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]:
    g = np.zeros(P)
    g[0] = true_snr * sig * np.sqrt(P)
    G1 = rng.normal(g, sig, size=(trials, P))
    G2 = rng.normal(g, sig, size=(trials, P))
    ghat = 0.5 * (G1 + G2)
    V = 0.25 * np.sum((G1 - G2) ** 2, axis=1)
    old = np.linalg.norm(ghat, axis=1) / (np.sqrt(V) + 1e-12)
    deb = np.sqrt(np.maximum(np.sum(G1 * G2, axis=1), 0.0) / (V + 1e-12))
    rows.append((true_snr, old.mean(), np.median(old), np.percentile(old, [5, 95]), deb.mean(), np.median(deb), np.percentile(deb, [5, 95])))
    print(f"{true_snr:8.2f} | {old.mean():8.2f} {np.median(old):8.2f} [{np.percentile(old,5):.2f},{np.percentile(old,95):.2f}] | "
          f"{deb.mean():8.2f} {np.median(deb):8.2f} [{np.percentile(deb,5):.2f},{np.percentile(deb,95):.2f}]")

# Assertions: legacy estimator has a ~1 noise floor and debiased removes most of it
zero_old = rows[0][1]; zero_deb_med = rows[0][5]
assert zero_old > 0.9, zero_old
assert zero_deb_med < 0.2, zero_deb_med
# debiased estimator should be closer to truth than old at low SNR 0 and 0.5
for r in rows[:3]:
    assert abs(r[4] - r[0]) <= abs(r[1] - r[0]) + 0.15, r
print("SNR ESTIMATOR CHECK PASSED")
