"""Numerical sanity checks for Proposition 1, Lemma 2, the damped Theorem 1 bounds and Corollary 1."""
import numpy as np

rng = np.random.default_rng(3)

# Proposition 1: M^{-1} g maximizes g^T d under d^T M d <= 1
p = 12
A = rng.normal(size=(p, p))
M = A @ A.T + 0.5 * np.eye(p)
g = rng.normal(size=p)
d_star = np.linalg.solve(M, g)
d_star = d_star / np.sqrt(g @ d_star)
best_random = -np.inf
for _ in range(20000):
    v = rng.normal(size=p)
    v = v / np.sqrt(v @ M @ v)
    best_random = max(best_random, g @ v)
print(f"Prop. 1: g^T d* = {g @ d_star:.6f}; best of 20000 feasible random directions = {best_random:.6f}")
assert g @ d_star >= best_random - 1e-9
assert abs(d_star @ M @ d_star - 1) < 1e-12

# Lemma 2: scalar bias-variance optimum
mu, g0, Sigma = 1.3, 2.0, 0.5
snr = g0 / Sigma
a = g0 / mu
lam_star = mu / snr ** 2
mse_star = a ** 2 / (1 + snr ** 2)
lams = np.logspace(-4, 2, 20001)
mse = (Sigma ** 2 + lams ** 2 * (g0 / mu) ** 2) / (mu + lams) ** 2
lam_num = lams[np.argmin(mse)]
print(f"Lemma 2: SNR={snr:.2f}, lambda*={lam_star:.6f} (grid argmin {lam_num:.6f}), "
      f"MSE(lam*)={mse_star:.8f} (grid {mse.min():.8f}), MSE(0)={a**2/snr**2:.8f}")
assert abs(lam_num - lam_star) / lam_star < 1e-3
assert abs(mse.min() - mse_star) / mse_star < 1e-5
assert mse_star < a ** 2 / snr ** 2

# Corollary 1 recursion on a strongly concave quadratic in the M=I metric
mu_PL, L, sigma_M = 0.8, 2.0, 0.1
delta0 = 1.0
K = 200
delta = delta0
floor = sigma_M ** 2 / (2 * mu_PL)
for _ in range(K):
    delta = (1 - mu_PL / L) * delta + sigma_M ** 2 / (2 * L)
bound = (1 - mu_PL / L) ** K * delta0 + floor
print(f"Corollary 1: recursion after K={K}: {delta:.6e}; closed form bound: {bound:.6e}; noise floor: {floor:.6e}")
assert abs(delta - bound) < 1e-12 and delta >= floor - 1e-15
# Operator inequality (18b): (1+lambar/mu)^-1 M^-1 <= (M+lam I)^-1 <= M^-1
n = 6
B = rng.normal(size=(n, n))
Mmat = B @ B.T
Mmat = Mmat + (0.4 - np.linalg.eigvalsh(Mmat)[0]) * np.eye(n)
mu_lb = 0.4
lam_bar = 2.0
lam = 1.2
A = np.linalg.inv(Mmat + lam * np.eye(n))
Minv = np.linalg.inv(Mmat)
low = (1.0 + lam_bar / mu_lb) ** (-1) * Minv
print("Ineq. (18b): min eig(A - low) = %.3e, min eig(M^-1 - A) = %.3e"
      % (np.linalg.eigvalsh(A - low)[0], np.linalg.eigvalsh(Minv - A)[0]))
assert np.linalg.eigvalsh(A - low)[0] >= -1e-12
assert np.linalg.eigvalsh(Minv - A)[0] >= -1e-12

# Damped PL recursion: tilde_mu = mu_PL / (1 + lam_bar/mu_lb)
mu_pl, lam_bar_pl, mu_lb = 0.8, 2.0, 0.4
tilde_mu = mu_pl / (1.0 + lam_bar_pl / mu_lb)
delta = 1.0
for _ in range(1000):
    delta = (1 - tilde_mu / L) * delta + sigma_M ** 2 / (2 * L)
floor_d = sigma_M ** 2 / (2 * tilde_mu)
print(f"Damped recursion: tilde_mu={tilde_mu:.4f}, after K=1000 delta={delta:.6e}, floor={floor_d:.6e}")
assert abs(delta - floor_d) < 1e-9 and floor_d > sigma_M ** 2 / (2 * mu_pl)
print("ALL THEORY CHECKS PASSED")
