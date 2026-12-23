"""Numerical validation of tomography, estimated QFIM and shot accounting."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantum_layer as ql
import quantum_policy as qp


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def main():
    ctx, R = qp.make_contexts(), qp.make_rewards()
    rng = np.random.default_rng(11)

    # 1. PSD projection properties
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho_bad = 0.5 * (A + A.conj().T)
    rho_psd = ql.project_psd_trace1(rho_bad)
    check(abs(np.trace(rho_psd) - 1.0) < 1e-10, "projected state has unit trace")
    check(np.linalg.eigvalsh(rho_psd).min() > -1e-10, "projected state is PSD")
    check(np.allclose(rho_psd, rho_psd.conj().T, atol=1e-10), "projected state is Hermitian")

    # 2. tomography accuracy for pure and noisy states
    for p_noise in (0.0, 0.05):
        pol = qp.PQCPolicy(3, 3, p_noise)
        theta = np.random.default_rng(3).normal(0.0, 0.3, pol.n_params)
        psi0 = ctx[0]
        rho = ql._state_rho(pol, theta, psi0)
        rho_hat = ql.tomography_rho(rho, 40000, rng)
        err = float(np.linalg.norm(rho_hat - rho))
        check(err < 0.03, f"tomography recovers rho at 40k shots (p_noise={p_noise}, err={err:.4f})")
        check(abs(np.trace(rho_hat) - 1.0) < 1e-8, "tomography estimate has unit trace")

    # 3. estimated QFIM converges to exact QFIM with many shots
    for p_noise, tol in ((0.0, 0.12), (0.05, 0.08)):
        pol = qp.PQCPolicy(3, 3, p_noise)
        theta = np.random.default_rng(5).normal(0.0, 0.3, pol.n_params)
        F_ex = pol.evaluate(theta, ctx, R)["Fq"]
        F_est = ql.estimated_qfim(pol, theta, ctx, 4096, rng)
        rel = float(np.linalg.norm(F_est - F_ex) / np.linalg.norm(F_ex))
        check(rel < tol, f"estimated QFIM converges (p_noise={p_noise}, rel err={rel:.4f})")
        check(np.linalg.eigvalsh(F_est).min() > -1e-9, "estimated QFIM is PSD")

    # 4. analytic policy gradient matches finite differences (inherited simulator)
    pol = qp.PQCPolicy(3, 3, 0.05)
    theta = np.random.default_rng(7).normal(0.0, 0.3, pol.n_params)
    res = pol.evaluate(theta, ctx, R)
    h = 1e-6
    errs = []
    for i in range(pol.n_params):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += h; tm[i] -= h
        Jp = pol.evaluate(tp, ctx, R, need_qfim=False, need_policy_fim=False)["J"]
        Jm = pol.evaluate(tm, ctx, R, need_qfim=False, need_policy_fim=False)["J"]
        errs.append((Jp - Jm) / (2 * h))
    err = float(np.max(np.abs(np.array(errs) - res["grad"])))
    check(err < 1e-7, f"analytic policy gradient matches FD (max err {err:.2e})")

    # 5. shot accounting of the estimated QNG loop
    pol = qp.PQCPolicy(3, 3, 0.0)
    theta0 = np.random.default_rng(9).normal(0.0, 0.3, pol.n_params)
    steps, shots, n_tomo = 4, 32, 16
    Kctx = len(ctx)
    grad_cost = Kctx * shots
    tomo_cost = 27 * n_tomo * Kctx
    th1, h1 = ql.qng_estimated_loop(pol, theta0, ctx, R, steps=steps, shots=shots, n_tomo=n_tomo,
                                    rng=np.random.default_rng(1), recompute_every=1)
    check(h1["shots"][-1] == steps * (grad_cost + tomo_cost), "shot accounting: QFIM every step")
    check(len(h1["J"]) == steps + 1 and np.all(np.isfinite(h1["J"])), "history has finite J values")
    th5, h5 = ql.qng_estimated_loop(pol, theta0, ctx, R, steps=steps, shots=shots, n_tomo=n_tomo,
                                    rng=np.random.default_rng(1), recompute_every=5)
    check(h5["shots"][-1] == steps * grad_cost + tomo_cost, "shot accounting: amortised QFIM (every 5)")
    check(np.all(np.diff(h1["shots"]) >= 0) and np.all(np.diff(h5["shots"]) >= 0),
          "cumulative shots are non-decreasing")

    print("ALL QUANTUM CHECKS PASSED")


if __name__ == "__main__":
    main()
