"""Unit and property tests for the MOSS-mini core, control and surrogate layers."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moss_core as mc
import moss_control as ctl
import surrogate as sg


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def main():
    cfg = mc.MOSSConfig()
    nom = mc.build_nominal(cfg)
    M, N = cfg.M, cfg.N

    # 1. expm: rotation matrix and zero / nilpotent
    th = 0.7
    R = np.array([[0.0, -th], [th, 0.0]])
    E = mc.expm(R)
    check(np.allclose(E, [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], atol=1e-12),
          "expm reproduces a planar rotation")
    check(np.allclose(mc.expm(np.zeros((3, 3))), np.eye(3), atol=1e-15), "expm(0)=I")

    # 2. nominal vs RK4 true plant when parameters match and nonlinearities are off
    plant = mc.TruePlant(cfg, seed=0, mismatch=False, nonlinear=False, disturbance=False)
    x = np.zeros(cfg.n_x)
    u_seq = np.stack([0.5 + 0.3 * np.sin(0.2 * k + np.arange(N)) for k in range(30)])
    max_diff = 0.0
    for k in range(30):
        x = nom["A"] @ x + nom["B"] @ u_seq[k]
        xt = plant.step(u_seq[k], k)
        max_diff = max(max_diff, float(np.max(np.abs(x - xt))))
    check(max_diff < 1e-5, f"nominal discrete model matches RK4 truth (max diff {max_diff:.2e})")

    # 3. ring stiffness properties
    K = nom["K"]
    check(np.allclose(K, K.T), "ring stiffness is symmetric")
    check(np.allclose(K.sum(axis=1), cfg.gamma), "ring stiffness rows sum to gamma")
    check(np.allclose(nom["strain_mat"] @ np.ones(M), 0.0, atol=1e-12), "uniform displacement has zero strain")

    # 4. q accumulation and determinism
    p1 = mc.TruePlant(cfg, seed=5)
    p2 = mc.TruePlant(cfg, seed=5)
    for k in range(10):
        u = np.full(N, 0.3 + 0.05 * k)
        a = p1.step(u, k)
        b = p2.step(u, k)
    check(np.allclose(a, b), "true plant is deterministic for a fixed seed")
    check(abs(a[-1] - cfg.dt * sum(N * (0.3 + 0.05 * k) for k in range(10))) < 1e-12,
          "progress q accumulates dt*sum(u)")

    # 5. Kalman covariance remains symmetric PSD and finite
    kf = mc.KalmanFilter(nom, cfg)
    kf.reset()
    rng = np.random.default_rng(0)
    for k in range(20):
        kf.predict(np.full(N, 0.4))
        kf.update(mc.make_measurement(np.zeros(cfg.n_x), cfg, rng))
    check(np.allclose(kf.P, kf.P.T, atol=1e-10), "KF covariance is symmetric")
    check(np.linalg.eigvalsh(kf.P).min() > -1e-12, "KF covariance is PSD")
    check(np.all(np.isfinite(kf.x)), "KF state is finite")

    # 6. ADMM QP against a known projection solution
    P = 2.0 * np.eye(3)
    G = np.vstack([np.eye(3), -np.eye(3)])
    qp = ctl.ADMMQP(P, G, rho=0.5, normalize=False, max_iter=2000, tol=1e-9)
    q = -2.0 * np.array([2.0, -1.0, 0.6])
    h = np.concatenate([np.ones(3), np.zeros(3)])
    z, _ = qp.solve(q, h)
    check(np.allclose(z, np.clip([2.0, -1.0, 0.6], 0, 1), atol=1e-5), "ADMM solves box-constrained projection")

    # 7. MPC feasibility at x=0
    mpc = ctl.MPC(nom, cfg)
    u0, U0 = mpc.solve(np.zeros(cfg.n_x))
    x = np.zeros(cfg.n_x)
    worst = -1e9
    for k in range(mpc.H):
        x = nom["A"] @ x + nom["B"] @ U0[k * N:(k + 1) * N]
        e, T, he, hT = mc.safety_values(x, cfg)
        worst = max(worst, e - (cfg.e_max - mpc.mar_e), T - (cfg.T_max - mpc.mar_T))
    check(worst < 2e-4, f"MPC plan satisfies tightened constraints (worst {worst:.2e})")
    check(-mpc.q @ U0 > 10.0, "MPC plan yields positive thrust")

    # 8. governor: alpha=1 when reference is safe; scaled action feasible
    gov = ctl.ReferenceGovernor(nom, cfg)
    x_safe = np.zeros(cfg.n_x)
    u_small = np.full(N, 0.2)
    u_out, alpha = gov(x_safe, u_small)
    check(abs(alpha - 1.0) < 1e-12 and np.allclose(u_out, u_small), "governor leaves a safe reference untouched")
    u_big = np.ones(N)
    u_out, alpha = gov(x_safe, u_big)
    check(0.0 <= alpha <= 1.0, "governor alpha lies in [0,1]")
    # explicit rollout of the scaled constant command must be inside tightened limits
    worst = -1e9
    x = x_safe.copy()
    for k in range(gov.K):
        x = nom["A"] @ x + nom["B"] @ u_out
        e, T, he, hT = mc.safety_values(x, cfg)
        worst = max(worst, e - (cfg.e_max - gov.mar_e), T - (cfg.T_max - gov.mar_T))
    check(worst < 1e-5, f"governor output keeps nominal rollout safe (worst {worst:.2e})")
    check(gov._max_viol(x_safe, (alpha + 0.02) * u_big) > 0.0 or alpha == 1.0,
          "alpha is near the maximal safe scale")

    # 9. linear policy output range
    pol = ctl.attach_strain(ctl.LinearPolicy(cfg), nom)
    th = np.random.default_rng(1).normal(0, 0.5, pol.n_params)
    x_rand = np.random.default_rng(2).normal(0, 0.01, cfg.n_x)
    u = pol(th, x_rand, 10)
    check(u.shape == (N,) and np.all((u >= 0) & (u <= 1)), "linear policy outputs N commands in [0,1]")

    # 10. closed-loop smoke tests
    r_const = ctl.run_episode("const", seed=0, cfg=cfg, nom=nom, shield=False)
    r_max = ctl.run_episode("max", seed=0, cfg=cfg, nom=nom, shield=False)
    check(r_const["viol_steps"] == 0, "constant 0.40 baseline is safe on seed 0")
    check(r_max["viol_steps"] > 0, "max-thrust baseline violates constraints on seed 0")
    r_gov = ctl.run_episode("mpc", seed=0, cfg=cfg, nom=nom, shield=True)
    check(r_gov["viol_steps"] == 0, "MPC+governor has zero violations on seed 0")
    check(r_gov["progress"] > 35.0, "MPC+governor makes substantial progress")

    # 11. MLP gradient check and AUROC
    mlp = sg.MLP([6, 8, 8, 4], seed=3, weight_decay=0.0)
    X = np.random.default_rng(4).normal(size=(5, 6))
    Y = np.random.default_rng(5).normal(size=(5, 4))
    yhat, cache = mlp.forward(X, cache=True)
    gW, gb = mlp.backward(cache, yhat, Y)
    eps = 1e-6
    for li in range(3):
        W0 = mlp.W[li].copy()
        i, j = 0, 0
        mlp.W[li][i, j] = W0[i, j] + eps
        lp = float(np.mean((mlp.forward(X) - Y) ** 2))
        mlp.W[li][i, j] = W0[i, j] - eps
        lm = float(np.mean((mlp.forward(X) - Y) ** 2))
        mlp.W[li][i, j] = W0[i, j]
        num = (lp - lm) / (2 * eps)
        check(abs(num - gW[li][i, j]) < 1e-6, f"MLP backprop layer {li} matches finite differences")
    check(abs(sg.auroc([1.0, 2.0, 3.0], [0.0, 0.5, 0.2]) - 1.0) < 1e-12, "AUROC perfect separation is 1")
    check(abs(sg.auroc([1.0, 2.0], [3.0, 4.0])) < 1e-12, "AUROC reversed separation is 0")
    check(abs(sg.auroc([1.0, 2.0], [1.0, 2.0]) - 0.5) < 1e-12, "AUROC random is 0.5")

    print("ALL CORE CHECKS PASSED")


if __name__ == "__main__":
    main()
