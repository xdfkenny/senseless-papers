"""Controlled quadratic experiment for Theorem 1 / Corollary 1.

J(theta) = J* - (mu_PL/2)||theta-theta*||^2, metric M = mu I.
Take mu = 1, mu_PL = 1, L = 1, eta = 1/L = 1, so all constants are known and
the PL inequality holds with equality. With damping lambda, tilde_mu =
mu_PL/(1+lambda/mu). At each step g_hat = g + eps, where eps has total
variance sigma_M^2 = sigma^2 / N_sh. We compare the empirical mean gap after K
steps over many Monte Carlo trials with the Corollary 1 bound:
  E[J*-J_K] <= (1 - tilde_mu/L)^K (J*-J_0) + sigma_M^2/(2 tilde_mu).
"""
import os, sys
import numpy as np

rng = np.random.default_rng(123)
mu, mu_pl, L = 1.0, 1.0, 1.0
eta = 1.0 / L
P = 1                      # scalar parameter for an exact controlled check
sigma2 = 1.0               # numerator of gradient noise variance
delta0 = 1.0               # J* - J(theta_0)
K = 300
trials = 20000
theta_star = 0.0
print(f"Quadratic controlled test: mu={mu}, mu_PL={mu_pl}, L={L}, eta={eta}, delta0={delta0}, K={K}, trials={trials}")
print(f"{'lambda':>6s} {'N_sh':>5s} {'sigma2/N':>9s} {'empirical gap':>14s} {'bound (23)':>12s} {'floor':>10s} {'ratio emp/floor':>15s}")
for lam in [0.0, 0.5, 2.0]:
    tilde_mu = mu_pl / (1.0 + lam / mu)
    for n_sh in [4, 16, 64, 256]:
        sigma_M2 = sigma2 / n_sh
        # start at theta_0 such that delta0 = (mu_PL/2) theta_0^2 = delta0
        theta0 = np.sqrt(2.0 * delta0 / mu_pl)
        th = np.full(trials, theta0)
        for _ in range(K):
            g = -mu_pl * (th - theta_star)   # exact gradient of J
            eps = rng.normal(0.0, np.sqrt(sigma_M2), size=trials)
            th = th + eta * (g + eps) / (mu + lam)
        gap_emp = np.mean(0.5 * mu_pl * th ** 2)
        bound = (1.0 - tilde_mu / L) ** K * delta0 + sigma_M2 / (2.0 * tilde_mu)
        floor = sigma_M2 / (2.0 * tilde_mu)
        print(f"{lam:6.1f} {n_sh:5d} {sigma_M2:9.5f} {gap_emp:14.6f} {bound:12.6f} {floor:10.6f} {gap_emp/floor:15.3f}")
        assert gap_emp <= bound * 1.03 + 1e-6, (lam, n_sh, gap_emp, bound)
print("QUADRATIC THEOREM CHECK PASSED")
