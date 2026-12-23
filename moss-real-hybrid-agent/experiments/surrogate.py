"""
Learned surrogate + ensemble uncertainty for the MOSS-mini testbed.

A small NumPy MLP ensemble (64 -> 64 -> 64 -> 56) is trained to emulate the
nonlinear true plant one-step map (y, w, T, u) -> (y', w', T').  The nominal
linear digital twin is the baseline.  We report:
  * one-step and 25-step rollout RMSE (strain, velocity, temperature),
  * inference speed (single and batched),
  * ensemble epistemic uncertainty: correlation with error, OOD AUROC and
    Gaussian-interval coverage.
"""
from __future__ import annotations

import time

import numpy as np

import moss_core as mc


# ---------------------------------------------------------------------------
# MLP (NumPy, manual backprop, Adam)
# ---------------------------------------------------------------------------
class MLP:
    def __init__(self, sizes, seed=0, weight_decay=1e-5):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            if i < len(sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            self.W.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
        self.wd = weight_decay
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X, cache=False):
        h = X
        hs = [X]
        zs = []
        for i in range(len(self.W) - 1):
            z = h @ self.W[i] + self.b[i]
            zs.append(z)
            h = np.maximum(z, 0.0)
            hs.append(h)
        y = h @ self.W[-1] + self.b[-1]
        if cache:
            return y, (hs, zs)
        return y

    def backward(self, cache, y, target):
        hs, zs = cache
        n = len(y)
        d = 2.0 * (y - target) / (n * target.shape[1])
        gradsW = [None] * len(self.W)
        gradsb = [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            gradsW[i] = hs[i].T @ d + self.wd * self.W[i]
            gradsb[i] = d.sum(axis=0)
            if i > 0:
                dh = d @ self.W[i].T
                d = dh * (zs[i - 1] > 0.0)
        return gradsW, gradsb

    def adam_step(self, gradsW, gradsb, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i in range(len(self.W)):
            self.mW[i] = beta1 * self.mW[i] + (1 - beta1) * gradsW[i]
            self.vW[i] = beta2 * self.vW[i] + (1 - beta2) * gradsW[i] ** 2
            mh = self.mW[i] / (1 - beta1 ** self.t)
            vh = self.vW[i] / (1 - beta2 ** self.t)
            self.W[i] -= lr * mh / (np.sqrt(vh) + eps)
            self.mb[i] = beta1 * self.mb[i] + (1 - beta1) * gradsb[i]
            self.vb[i] = beta2 * self.vb[i] + (1 - beta2) * gradsb[i] ** 2
            mh = self.mb[i] / (1 - beta1 ** self.t)
            vh = self.vb[i] / (1 - beta2 ** self.t)
            self.b[i] -= lr * mh / (np.sqrt(vh) + eps)

    def fit(self, X, Y, epochs=120, batch=128, lr=1e-3, seed=0, lr_floor=0.1, verbose=False):
        rng = np.random.default_rng(seed)
        n = len(X)
        losses = []
        for ep in range(epochs):
            idx = rng.permutation(n)
            lr_ep = lr * (lr_floor + (1 - lr_floor) * 0.5 * (1 + np.cos(np.pi * ep / epochs)))
            tot = 0.0
            for start in range(0, n, batch):
                b = idx[start:start + batch]
                yhat, cache = self.forward(X[b], cache=True)
                loss = float(np.mean((yhat - Y[b]) ** 2))
                tot += loss * len(b)
                gW, gb = self.backward(cache, yhat, Y[b])
                self.adam_step(gW, gb, lr=lr_ep)
            losses.append(tot / n)
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                print(f"   ep {ep}: loss {losses[-1]:.3e}", flush=True)
        return losses


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def _surrogate_plant_cfg():
    """True plant used for the surrogate experiment: disturbance-free but with
    deliberately stronger nonlinearity/mismatch so the residual is identifiable."""
    import copy
    c = copy.deepcopy(mc.MOSSConfig())
    c.dist_amp = 0.0
    c.impulse_prob = 0.0
    c.true_omega = 2.06
    c.true_zeta = 0.095
    c.true_force = 0.965
    c.true_gamma = 0.023
    c.cubic = 0.2
    c.cooling_beta = 2.0
    return c


def generate_dataset(cfg=None, n_traj=160, steps=25, seed=0):
    """Transitions (x,u)->x' from the nonlinear true plant without disturbance."""
    if cfg is None:
        cfg = _surrogate_plant_cfg()
    rng = np.random.default_rng(seed)
    M, N = cfg.M, cfg.N
    xs, us, ys = [], [], []
    for tr in range(n_traj):
        plant = mc.TruePlant(cfg, seed=5000 + seed * 1000 + tr, mismatch=True,
                             nonlinear=True, disturbance=False)
        # initial state: mostly rest, sometimes a small perturbation
        x0 = np.zeros(cfg.n_x)
        if tr % 4 == 0:
            x0[:M] = rng.normal(0, 0.004, M)
            x0[M:2 * M] = rng.normal(0, 0.03, M)
            x0[2 * M:2 * M + N] = np.clip(rng.normal(2.0, 2.0, N), 0.0, 12.0)
        plant.reset(x0)
        regime = tr % 3
        # per-trajectory control parameters
        u0 = rng.uniform(0.25, 0.7, N)
        amps = rng.uniform(0.05, 0.35, (2, N))
        omegas = rng.uniform(0.05, 0.45, (2, N))
        phases = rng.uniform(0, 2 * np.pi, (2, N))
        base_force = rng.uniform(0.35, 0.9, N) if regime == 1 else None
        burst_t = rng.integers(0, steps, size=2) if regime == 2 else None
        for k in range(steps):
            if regime == 0:
                u = u0 + amps[0] * np.sin(omegas[0] * k + phases[0]) \
                    + amps[1] * np.sin(omegas[1] * k + phases[1]) + rng.normal(0, 0.04, N)
            elif regime == 1:
                u = base_force + 0.15 * np.sin(0.2 * k + phases[0]) + rng.normal(0, 0.05, N)
            else:
                u = np.full(N, 0.55) + rng.normal(0, 0.05, N)
                if np.any(burst_t == k):
                    u = np.full(N, 0.95) + rng.normal(0, 0.02, N)
            u = np.clip(u, 0.0, 1.0)
            x = plant.x.copy()
            xn = plant.step(u, k)
            xs.append(x[:2 * M + N].copy())
            us.append(u.copy())
            ys.append(xn[:2 * M + N].copy())
    return np.array(xs), np.array(us), np.array(ys)


# ---------------------------------------------------------------------------
# Residual surrogate ensemble: nominal linear twin + learned MLP residual
# ---------------------------------------------------------------------------
class ResidualSurrogateEnsemble:
    """Predict x' = A_nom x + B_nom u + MLP_residual(x, u).

    The residual (mismatch + nonlinearity) is normalised per component; an
    ensemble of K MLPs gives an epistemic uncertainty estimate.
    """

    def __init__(self, nom, X, U, Y, n_members=5, hidden=64, epochs=110, batch=128,
                 lr=1e-3, seed=0, bootstrap=True, verbose=False):
        self.nom = nom
        self.X = np.concatenate([X, U], axis=1)  # (n, 64)
        # nominal prediction for every training row
        Nnom = np.empty_like(Y)
        x_aug = np.zeros((len(X), 57))
        x_aug[:, :56] = X
        Nnom = (x_aug @ nom["A"].T + U @ nom["B"].T)[:, :56]
        R = Y - Nnom
        self.x_mean = self.X.mean(axis=0)
        self.x_std = self.X.std(axis=0) + 1e-8
        self.r_mean = R.mean(axis=0)
        self.r_std = R.std(axis=0) + 1e-8
        Xn = (self.X - self.x_mean) / self.x_std
        Rn = (R - self.r_mean) / self.r_std
        self.members = []
        self.losses = []
        rng = np.random.default_rng(seed + 777)
        n = len(Xn)
        for m in range(n_members):
            if bootstrap:
                idx = rng.integers(0, n, size=n)
            else:
                idx = rng.permutation(n)
            mlp = MLP([self.X.shape[1], hidden, hidden, Y.shape[1]], seed=seed * 100 + m)
            losses = mlp.fit(Xn[idx], Rn[idx], epochs=epochs, batch=batch, lr=lr,
                             seed=seed * 100 + m + 17, verbose=False)
            self.members.append(mlp)
            self.losses.append(losses)
            if verbose:
                print(f"  member {m}: final loss {losses[-1]:.4e}", flush=True)

    def nominal(self, x, u):
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        single = x.ndim == 1
        if single:
            x = x[None, :]
            u = u[None, :]
        x_aug = np.zeros((len(x), 57))
        x_aug[:, :56] = x[:, :56]
        out = (x_aug @ self.nom["A"].T + u @ self.nom["B"].T)[:, :56]
        return out[0] if single else out

    def predict(self, x, u):
        """Return (mean next state, residual std, per-member predictions)."""
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        single = x.ndim == 1
        if single:
            x = x[None, :]
            u = u[None, :]
        inp = np.concatenate([x, u], axis=-1)
        inp_n = (inp - self.x_mean) / self.x_std
        base = self.nominal(x, u)
        preds = []
        for mlp in self.members:
            res = mlp.forward(inp_n) * self.r_std + self.r_mean
            preds.append(base + res)
        preds = np.array(preds)  # (K, B, 56)
        mean = preds.mean(axis=0)
        std = preds.std(axis=0, ddof=1)
        if single:
            return mean[0], std[0], preds[:, 0, :]
        return mean, std, preds

    def to_json(self):
        return {
            "x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
            "r_mean": self.r_mean.tolist(), "r_std": self.r_std.tolist(),
            "members": [{"W": [w.tolist() for w in m.W], "b": [b.tolist() for b in m.b]}
                        for m in self.members],
        }


def auroc(scores_pos, scores_neg):
    """Rank-based AUROC with ties counted as 0.5."""
    pos = np.asarray(scores_pos, dtype=float)
    neg = np.asarray(scores_neg, dtype=float)
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[order[j + 1]] == allv[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
